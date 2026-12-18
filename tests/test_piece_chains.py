"""The chains over pieces (``piece_chains``) against a posterior that is small enough to be summed over all its nodes."""
from __future__ import annotations

import gc
import tracemalloc
import weakref
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numba
import numpy as np
import pytest

from sv_pgs import piece_chains, piece_sweeps
from sv_pgs.code_products import CodeBlockTile
from sv_pgs.dual_solve import covariate_whitener
from sv_pgs.memory_broker import HOST, MemoryBroker
from sv_pgs.piece_chains import SUMS, PieceChains, chains_bytes, chains_of, common_bytes, explained_bytes, links
from sv_pgs.piece_sweeps import Part, Pieces, _Tables, half_bytes
from sv_pgs.posterior_chains import READS, _factor, _Sampling, rescaled
from sv_pgs.shared_covariates import Adjusted, shared_covariates
from sv_pgs.shared_crosses import cross_bytes
from sv_pgs.side_by_side import side_by_side
from tests.test_piece_sweeps import Source, made, part_of


def linked_problem(seed: int, ancestry: bool = False, samples: int = 400) -> dict:
    """Eight members: a record and a near copy; a record and a near copy of its negative; one that doesn't vary; two in a block of their own; and after them, in the first
    block, the first record's negative, a member of its tie group. So the pieces' order isn't the members'. The first and the fourth record have an effect. With ``ancestry`` the records of the first block, one of the second and the outcome follow a
    covariate, and what is linked for that alone isn't linked beside it."""
    rng = np.random.default_rng(seed)
    side = np.where(rng.random(samples) < 0.5, -1, 1) if ancestry else np.zeros(samples, dtype=np.int64)
    draws = (rng.integers(-60, 61, (4, samples)) + np.array([[50], [50], [50], [0]]) * side).astype(np.int8)
    covariates = np.column_stack([np.ones(samples), side] if ancestry else [np.ones(samples)])
    factor = covariate_whitener(np, covariates)

    def near(codes: np.ndarray) -> np.ndarray:
        return np.where(rng.random(samples) < 0.97, codes, rng.integers(-60, 61, samples) + 50 * side).astype(np.int8)

    blocks = [np.stack([draws[0], near(draws[0]), draws[1], -near(draws[1]), np.full(samples, 7, dtype=np.int8)]), draws[2:]]
    group, sign = np.array([0, 1, 2, 3, 4, 5, 6, 0]), np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0])
    means = [codes.mean(axis=1) for codes in blocks]
    scales = [np.where(codes.std(axis=1) > 0.0, codes.std(axis=1), 1.0) for codes in blocks]
    records = np.concatenate([(codes.T - middle) / scale for codes, middle, scale in zip(blocks, means, scales)], axis=1)
    outcome = records @ np.array([0.25, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0]) + 0.5 * side + rng.standard_normal(samples)
    design, residual = (values - covariates @ (factor @ (factor.T @ (covariates.T @ values))) for values in (records[:, group] * sign, outcome))
    chances = np.array([[0.9, 0.07, 0.03], [0.6, 0.3, 0.1]])
    return dict(
        tiles=[CodeBlockTile(codes, middle, scale, np, 1 << 24) for codes, middle, scale in zip(blocks, means, scales)], bounds=[(0, 5), (5, 7)],
        member_blocks=[np.array([3, 0, 7, 1, 4, 2]), np.array([6, 5])], group=group, sign=sign, classes=np.array([0, 1, 0, 1, 0, 1, 0, 1]), covariates=covariates,
        masks=np.ones((1, samples)), factors=[factor], projected=[design], residuals=residual[None],
        grid=np.log(np.broadcast_to([1e-4, 1e-2, 0.2], (1, 2, 3))).copy(), log_density=np.log(chances)[None], log_scale=rng.normal(0.0, 0.3, (8, 1)),
        squares=np.sum(design**2, axis=0)[:, None], noise=np.array([0.9]),
    )


def exact(problem: dict) -> tuple[float, dict[str, np.ndarray]]:
    """The log evidence but for a constant, and the posterior's mean, second moment and mean shift of each member and their covariances, from the normal posteriors at every choice of the members' nodes."""
    noise, design, members = problem["noise"][0], problem["projected"][0], np.arange(8)
    nodes = np.indices((3,) * members.size).reshape(members.size, -1).T
    log_variance = problem["log_scale"][:, 0] + problem["grid"][0][problem["classes"], nodes]
    gram, products = design.T @ design / noise, design.T @ problem["residuals"][0] / noise
    inverse = np.linalg.inv(gram + np.exp(-log_variance)[:, :, None] * np.eye(members.size))
    means = inverse @ products
    log_weight = problem["log_density"][0][problem["classes"], nodes].sum(axis=1) - 0.5 * log_variance.sum(axis=1) + 0.5 * np.linalg.slogdet(inverse)[1] + 0.5 * means @ products
    evidence = np.logaddexp.reduce(log_weight)
    weight = np.exp(log_weight - evidence)
    mean = weight @ means
    together = np.tensordot(weight, inverse, axes=1) + (means * weight[:, None]).T @ means - np.outer(mean, mean)
    return float(evidence), {
        "mean": mean, "second moment": weight @ (means**2 + inverse[:, members, members]), "shift": products - gram @ mean + np.diagonal(gram) * mean, "together": together,
    }


def chains_over(problem: dict, parts: list, traits: list[int], adjusted: list[Adjusted] | None = None, source: Source | None = None, **options) -> PieceChains:
    """The chains of each of ``parts``, all of one trait. Each trait number's covariates are its of ``adjusted``, or the problem's."""
    names = [(trait, chain) for trait, part in zip(traits, parts, strict=True) for chain in range(len(part.pieces))]
    covariates = [Adjusted.alone(problem["covariates"])] * len(traits) if adjusted is None else [adjusted[trait] for trait in sorted(traits)]
    return PieceChains(source or Source(), problem["group"], problem["sign"], covariates, parts, names=np.array(names), **options)


def adjusting(problem: dict, own: Adjusted, pieces: Pieces, count: int) -> Part:
    """``count`` chains of the problem's first model as one that adjusts for ``own``."""
    given = problem | dict(covariates=own.own, factors=[covariate_whitener(np, own.own * problem["masks"][0][:, None])])
    return chains_of(replace(part_of(given, 0, pieces), columns=(own.columns,)), count)


def read(chains: PieceChains, problem: dict, noise: np.ndarray, moving: list[int] | None = None) -> np.ndarray:
    chains.begin(noise, moving)
    for (start, _stop), tile in zip(problem["bounds"], problem["tiles"], strict=True):
        chains.step(start, tile)
    return chains.end()


@pytest.mark.parametrize("ancestry", [False, True])
def test_chains_have_the_posterior_s_moments(ancestry: bool) -> None:
    """Also where records are copies of each other or nearly so, with either sign, and where one doesn't vary. And the slopes are those of the evidence."""
    problem, count = linked_problem(1, ancestry), 16
    pieces, noise = Pieces(problem["member_blocks"]), np.repeat(problem["noise"], count)
    assert pieces.members.tolist() == [0, 1, 2, 3, 4, 7, 5, 6]
    chains = chains_over(problem, [chains_of(part_of(problem, 0, pieces), count)], [0], sets=range(count), passes=4, seed=5, numbers=2)
    # Two numbers that a law could be made of: how much more often the last two nodes come up, and one that widens the first and narrows the last.
    rates, stretches = np.array([[0.0, 1.0, 0.5], [-0.3, 0.0, 0.2]]), np.array([[0.0, 0.0, 0.0], [1.0, 0.0, -0.5]])
    chains.laws[0] = chains.laws[0]._replace(rates=rates, stretches=stretches)
    for turn in range(1_600):
        if turn == 100:
            chains.restart()
        read(chains, problem, noise)
    assert chains.visits.tolist() == [[6_000] * 2] * count
    averages = chains.averages()
    of = dict(zip(SUMS, np.moveaxis(averages, 1, 0)))
    found = {"mean": of["mean"], "second moment": of["variance"] + of["square of the mean"], "shift": of["shift"]}
    exactly = exact(problem)[1]
    for name in found:
        wanted = exactly[name]
        error = found[name].std(axis=0, ddof=1) / np.sqrt(count)
        assert np.all(np.abs(found[name].mean(axis=0) - wanted) <= 5.0 * error + 1e-4 * np.max(np.abs(wanted))), (name, found[name].mean(axis=0), wanted, error)
        assert np.max(error) < 0.1 * np.max(np.abs(wanted)), (name, error)
    slopes, far = averages[:, len(SUMS) :].sum(axis=2), 1e-4
    for number in range(2):
        evidence = [
            exact(problem | {"log_density": problem["log_density"] + way * far * rates[number], "grid": problem["grid"] + way * far * stretches[number]})[0] for way in (1.0, -1.0)
        ]
        wanted, error = (evidence[0] - evidence[1]) / (2.0 * far), slopes[:, number].std(ddof=1) / np.sqrt(count)
        assert abs(slopes[:, number].mean() - wanted) <= 5.0 * error + 1e-4, (number, slopes[:, number].mean(), wanted, error)
        assert error < 0.03, (number, error)
    np.testing.assert_array_equal(chains.last_averages(), averages)
    assert not chains.sums.any()


def test_the_overall_size_is_drawn_with_the_effects() -> None:
    """After every read all of a chain's effects and their variances go by a factor (``posterior_chains.rescaled``): the effects then have the posterior averaged over sizes."""
    problem, count = linked_problem(1), 16
    pieces, noise, random = Pieces(problem["member_blocks"]), np.repeat(problem["noise"], count), np.random.default_rng(3)
    chains = chains_over(problem, [chains_of(part_of(problem, 0, pieces), count)], [0], sets=range(count), passes=2, seed=5)

    def prior(size: float) -> float:
        return -0.5 * ((size - 1.0) / 1.2) ** 2

    sizes = []
    for turn in range(3_100):
        if turn == 100:
            chains.restart()
        read(chains, problem, noise)
        rescaled(chains, problem["residuals"][:1], float(np.sum(np.square(problem["residuals"][0]))), noise, noise, [prior] * count, random)
        if turn >= 100:
            sizes.append(chains.sizes.copy())
    places = np.linspace(-6.0, 8.0, 57)
    exactly = [exact(problem | {"log_scale": problem["log_scale"] + place}) for place in places]
    weight = np.array([evidence + prior(place - np.log(problem["noise"][0])) for place, (evidence, _moments) in zip(places, exactly)])
    weight = np.exp(weight - np.logaddexp.reduce(weight))
    of, own = dict(zip(SUMS, np.moveaxis(chains.averages(), 1, 0))), np.mean(sizes, axis=0)
    found = {"mean": of["mean"], "second moment": of["variance"] + of["square of the mean"], "size": own[:, None]}
    wanted = {name: (weight @ np.array([moments[name] for _evidence, moments in exactly])) for name in ("mean", "second moment")} | {"size": np.array([weight @ places])}
    for name, values in found.items():
        error = values.std(axis=0, ddof=1) / np.sqrt(count)
        assert np.all(np.abs(values.mean(axis=0) - wanted[name]) <= 5.0 * error + 2e-3 * np.max(np.abs(wanted[name]))), (name, values.mean(axis=0), wanted[name], error)
        assert np.max(error) < 0.1 * np.max(np.abs(wanted[name])), (name, error)


def test_a_size_without_a_density_ends_the_draw() -> None:
    """A comparison with NaN is never true, so the draw would go on for ever."""
    for nothing in (np.nan, -np.inf):
        with pytest.raises(FloatingPointError, match="log density"):
            _factor(lambda _size: nothing, np.random.default_rng(1))


def test_more_draws_than_the_chains_leave_are_refused_before_any_read():
    """The columns past the last state would stay as the file was made, without a word."""
    chains, target = 4, np.zeros(3)
    main = SimpleNamespace(projected_targets=[target], residual_dimension=[2], sites=[None])
    draws = np.empty((5, chains * READS + 1), dtype=np.float32)
    # Chains without anything to read: a walk that got as far as a read would stop with another error.
    with pytest.raises(ValueError, match="33 draws need 9 states of each of 4 chains"):
        _Sampling(main, 0, draws, 1, 0)._walk(SimpleNamespace(model_count=chains), [target], [lambda _place: 0.0] * chains)


def test_the_overall_size_is_drawn_where_next_to_no_noise_is_left():
    """With few people a chain can explain all but nothing of its trait. The likelihood is then 1e24 and its width 1e-12: a level less than that by about 1 is no
    other number, and a chain looked for its next size for ever."""
    asked = []

    def high(size: float) -> float:
        asked.append(size)
        assert len(asked) < 1_000, "it doesn't end"
        return 1e24 * np.exp(size) * (1.0 - 0.5 * np.exp(size))

    assert abs(_factor(high, np.random.default_rng(2))) < 1e-6

    chains, target, taken = 4_000, np.array([0.6, 0.8]), []
    # The effects explain the whole trait, so the best factor is 1.
    moving = SimpleNamespace(measured=lambda _targets: (np.zeros(chains), np.zeros(chains)), sizes=np.zeros(chains), resize=lambda factors, _targets: taken.append(factors))
    rescaled(moving, [target], float(target @ target), np.full(chains, 1e-24), np.ones(chains), [lambda _place: 0.0] * chains, np.random.default_rng(3))
    # Uniform over slices of half width sqrt(2 E) deviations, E exponential: a variance of two thirds.
    moves = (taken[0] - 1.0) / 1e-12
    assert abs(moves.mean()) < 0.06 and abs(np.mean(np.square(moves)) - 2.0 / 3.0) < 0.06


def test_a_chain_never_holds_more_than_counted() -> None:
    """Neither while it is made nor in its reads. With many people and few records the people are all that matters; what doesn't grow with the chains goes with the difference, as long as both times
    there are enough of them to make the peak. Each number of chains is measured once before it counts: the room for a product's sums stays with the genotypes, whoever asked for it first, and is counted
    there (``fit_memory.once_bytes``), and kernels are compiled for some numbers of columns alone."""
    samples, few, many = 20_000, 80, 160
    problem = linked_problem(1, samples=samples)
    pieces = Pieces(problem["member_blocks"])
    part = part_of(problem, 0, pieces)

    def most(count: int) -> tuple[int, int]:
        tracemalloc.start()
        try:
            chains = chains_over(problem, [chains_of(part, count)], [0], sets=2 * np.arange(count) // count, passes=1, seed=1)
            made = tracemalloc.get_traced_memory()[1]
            for _read in range(2):
                read(chains, problem, np.repeat(problem["noise"], count))
            return made, tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    for count in (few, many):
        most(count)
    counted = chains_bytes(many, 8, samples, 3) - chains_bytes(few, 8, samples, 3)
    made, whole = np.subtract(most(many), most(few))
    assert made <= whole <= 1.001 * counted <= 1.05 * whole


def test_what_a_trait_s_chains_have_in_common_is_counted_once() -> None:
    problem = made(3)
    pieces = Pieces(problem["member_blocks"])
    chains = chains_over(problem, [chains_of(part_of(problem, 0, pieces), 3)], [0], sets=range(3), passes=1, seed=1)
    state = chains._models
    common = {id(own): own.nbytes for own in (*state.held, *state.classes, *state.log_scale, *state.squares, chains._rows, chains._signs, chains.laws[0].log_scale)}
    assert common_bytes(pieces.members.size) == sum(common.values())


def named(row: np.ndarray) -> np.ndarray:
    """The partners in a row of ``links``."""
    return np.flatnonzero(np.unpackbits(row.view(np.uint8), bitorder="little"))


@pytest.mark.parametrize("members", [1, 63, 64, 65, 300])
def test_a_partner_is_drawn_by_its_number_among_a_record_s_own(members: int) -> None:
    """The number that chose from a list of partners in rising order chooses the same one here, so the chains are those of such lists. The first record has none, some have over 64."""
    rng, tables = np.random.default_rng(members), []
    for shift in (0.0, 1.0):  # few partners, and nearly all
        values = np.tril(rng.normal(shift, 0.2, (members, members)).clip(-1.0, 1.0), -1)
        values[:, 0] = 0.0
        tables.append(np.rint((values + values.T + np.eye(members)) / piece_sweeps._UNIT).astype(np.int16))
    linked, ends, partners = links(tables)
    for own, table in enumerate(tables):
        near = np.abs(table.astype(np.int64)) > int(piece_chains.LINKED / piece_sweeps._UNIT)
        np.fill_diagonal(near, False)
        assert not near[0].any() and (own == 0 or near.sum(axis=1).max() == max(members - 2, 0))
        np.testing.assert_array_equal(linked[ends[own] : ends[own + 1]], np.flatnonzero(near.any(axis=1)))
        for row, wanted in zip(partners[own], near, strict=True):
            np.testing.assert_array_equal(named(row), np.flatnonzero(wanted))
            assert [piece_chains._partner(row, number) for number in range(piece_chains._partner_count(row))] == np.flatnonzero(wanted).tolist()


def test_a_trait_s_trades_are_among_records_linked_beside_its_own_covariates() -> None:
    """The first two records follow the same ancestry and are else apart. The last two are alike within each ancestry and follow it in opposite ways, which hides that from the
    table. A trait without ancestry among its covariates keeps the table's pairs, and each has its own whatever stands beside it. The third trait has people of one ancestry
    only, among whom that is no covariate: its table is theirs, and ancestry explains nothing there."""
    rng, samples = np.random.default_rng(3), 4_000
    side, alike, draws = np.where(rng.random(samples) < 0.5, -1.0, 1.0), rng.standard_normal(samples), rng.standard_normal((4, samples))
    draws[2:] = np.sqrt(0.6) * alike + np.sqrt(0.4) * draws[2:]
    codes = np.clip(np.rint(20.0 * (draws + np.array([[1.0], [1.0], [0.6], [-0.6]]) * side)), -127, 127).astype(np.int8)
    middle, scale, covariates = codes.mean(axis=1), codes.std(axis=1), np.column_stack([np.ones(samples), side])
    training = np.column_stack([np.ones((samples, 2), dtype=bool), side > 0.0])
    adjusted = [own for own, _coefficients in shared_covariates(covariates, np.array([[True, True], [True, False], [True, True]]), training)]
    problem = dict(
        tiles=[CodeBlockTile(codes, middle, scale, np, 1 << 24)], bounds=[(0, 4)], group=np.arange(4), sign=np.ones(4), classes=np.zeros(4, dtype=np.int64), covariates=covariates,
        masks=np.ones((1, samples)), residuals=rng.standard_normal((1, samples)), grid=np.zeros((1, 1, 1)), log_density=np.zeros((1, 1, 1)), log_scale=np.zeros((4, 1)),
        squares=np.full((4, 1), float(samples)),
    )
    pieces, parts = Pieces([np.arange(4)]), []
    for own, people in zip(adjusted, training.T, strict=True):
        parts.append(adjusting(problem | dict(masks=people[None].astype(np.float64), residuals=problem["residuals"] * people), own, pieces, 1))
    wanted = [{(2, 3)}, {(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)}, {(2, 3)}]
    beside_ancestry = 1.0 - np.corrcoef(side, codes)[0, 1:] ** 2
    for traits in ([0], [1], [2], [0, 1], [1, 0], [2, 1], [1, 2, 0]):
        chains = chains_over(problem, [parts[trait] for trait in traits], traits, adjusted, sets=range(len(traits)), passes=1, seed=1)
        read(chains, problem, np.ones(len(traits)))
        assert len(chains._common.weighed) == len(traits) and len({id(own.tables) for own in chains._common.weighed}) == len({trait == 2 for trait in traits})
        for trait, own in zip(sorted(traits), chains._by_trait, strict=True):
            np.testing.assert_allclose(own.left, beside_ancestry if trait == 0 else np.ones(4), rtol=1e-9)
            (linked, _ends, (partners,)), = own.links.values()
            assert linked.nbytes + partners.nbytes + own.load.nbytes + own.left.nbytes <= explained_bytes(4, own.lanes)
            pairs = {(int(j), int(i)) for j in linked for i in named(partners[j])}
            assert pairs == wanted[trait] | {(i, j) for j, i in wanted[trait]}


def test_the_table_of_all_people_alike_is_made_for_a_trait_that_goes_by_it() -> None:
    problem, source = ancestry_problem(3), Source()
    pieces = Pieces(problem["member_blocks"])
    for model, made_it in ((1, False), (0, True)):  # the people of the second trait have weights of their own
        chains = chains_over(problem, [chains_of(part_of(problem, model, pieces), 2)], [0], source=source, sets=range(2), passes=1, seed=1)
        read(chains, problem, np.ones(2))
        assert ((_Tables, pieces.key) in source.kept()) == made_it


def test_what_people_s_weights_make_is_one_for_all_chains_on_a_source_for_as_long_as_one_is_there() -> None:
    problem = linked_problem(4, ancestry=True)
    pieces = Pieces(problem["member_blocks"])

    def begun(source: Source, seed: int) -> PieceChains:
        chains = chains_over(problem, [chains_of(part_of(problem, 0, pieces), 2)], [0], source=source, sets=range(2), passes=2, seed=seed)
        read(chains, problem, np.ones(2))
        return chains

    source = Source()
    one, other = begun(source, 1), begun(source, 2)
    held, = one._common.weighed
    assert other._common.weighed == [held]
    assert_same(other, begun(Source(), 2))
    there = weakref.ref(held)
    del held, one
    gc.collect()
    assert there() is not None
    del other
    gc.collect()
    assert there() is None


def in_part(codes: np.ndarray, outcome: np.ndarray, weights: np.ndarray, count: int) -> tuple[list[Adjusted], list[dict], list[Part]]:
    """Eight records in one piece, and ``count`` chains for each trait, in which people have its column of ``weights``. A record that these don't vary at has a square of 0, as the package has it."""
    middle, scale, covariates = codes.mean(axis=1), codes.std(axis=1), np.ones((codes.shape[1], 1))
    adjusted = [own for own, _coefficients in shared_covariates(covariates, np.ones((weights.shape[1], 1), dtype=bool), weights > 0.0)]
    records, pieces, problems, parts = (codes.T - middle) / scale, Pieces([np.arange(8)]), [], []
    for own, root in zip(adjusted, np.sqrt(weights.T), strict=True):
        basis = own.own * root[:, None] @ covariate_whitener(np, own.own * root[:, None])
        design, residual = (values - basis @ (basis.T @ values) for values in (records * root[:, None], outcome * root))
        left, whole = np.sum(design**2, axis=0), np.sum((records * root[:, None]) ** 2, axis=0)
        problems.append(dict(
            tiles=[CodeBlockTile(codes, middle, scale, np, 1 << 24)], bounds=[(0, 8)], group=np.arange(8), sign=np.ones(8), classes=np.zeros(8, dtype=np.int64), covariates=covariates,
            masks=root[None], projected=[design], residuals=residual[None], grid=np.log([[[1e-4, 1e-2, 0.2]]]), log_density=np.log([[[0.7, 0.2, 0.1]]]),
            log_scale=np.zeros((8, 1)), squares=np.where(left > codes.shape[1] * np.finfo(np.float64).eps * whole, left, 0.0)[:, None], noise=np.array([1.0]),
        ))
        parts.append(adjusting(problems[-1], own, pieces, count))
    return adjusted, problems, parts


def have_their_posteriors(adjusted: list[Adjusted], problems: list[dict], parts: list[Part], count: int) -> None:
    """The traits' chains beside each other have the exact mean and second moment of every effect, within their own error, which is small."""
    chains = chains_over(problems[0], parts, list(range(len(parts))), adjusted, sets=range(len(parts) * count), passes=4, seed=5)
    for turn in range(450):
        if turn == 50:
            chains.restart()
        read(chains, problems[0], np.ones(len(parts) * count))
    of = dict(zip(SUMS, np.moveaxis(chains.averages(), 1, 0)))
    found = {"mean": of["mean"], "second moment": of["variance"] + of["square of the mean"]}
    for trait, problem in enumerate(problems):
        wanted, own = exact(problem)[1], slice(trait * count, (trait + 1) * count)
        for name, values in found.items():
            error = values[own].std(axis=0, ddof=1) / np.sqrt(count)
            assert np.all(np.abs(values[own].mean(axis=0) - wanted[name]) <= 5.0 * error + 2e-3 * np.max(np.abs(wanted[name]))), (trait, name, values[own].mean(axis=0), wanted[name], error)
            assert np.max(error) < 0.1 * np.max(np.abs(wanted[name])), (trait, name, error)


def test_a_trait_goes_by_the_links_among_its_own_people() -> None:
    """Four records are near copies of each other, one with the other sign, among a quarter of the people and independent among the others. The first trait is measured in that quarter
    alone. By everybody's table hardly anything would link the four: each would take all of their signal, the next pass as much with the other sign, and the chain would grow without
    end. The second trait is measured in everybody. In the third all people count, but those of the quarter fifty times as much, as in a disease that mostly they have. All three have their
    posterior, beside each other."""
    rng, samples, count = np.random.default_rng(6), 1_600, 12
    quarter, codes = np.arange(samples) % 4 == 0, rng.integers(-60, 61, (8, samples)).astype(np.int8)
    for copy, way in ((1, 1), (2, 1), (3, -1)):
        codes[copy] = np.where(quarter & (rng.random(samples) < 0.95), way * codes[0], codes[copy])
    outcome = (codes.T - codes.mean(axis=1)) / codes.std(axis=1) @ np.array([0.3, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0])
    outcome += rng.standard_normal(samples)
    have_their_posteriors(*in_part(codes, outcome, np.column_stack([quarter, np.ones(samples), np.where(quarter, 1.0, 0.02)]), count), count)


def test_a_trait_s_chains_have_the_same_bits_whether_its_tables_stay_or_are_made_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """For a trait that a quarter of the people lack, one that only they have, and one whose people all count by weights of their own, as a yes/no trait's do. And the log says what was made again."""
    rng, samples, again = np.random.default_rng(11), 1_600, list[tuple[str, int]]()
    quarter, codes = np.arange(samples) % 4 == 0, rng.integers(-60, 61, (8, samples)).astype(np.int8)
    codes[1] = np.where(rng.random(samples) < 0.8, codes[0], codes[1])
    outcome, everybody_s, own = 0.01 * codes[0] + rng.standard_normal(samples), cross_bytes(8, samples), half_bytes(8)
    adjusted, problems, parts = in_part(codes, outcome, np.column_stack([~quarter, quarter, rng.uniform(0.2, 1.0, samples)]), 2)
    monkeypatch.setattr(piece_chains, "timing", lambda phase, _seconds, pieces: again.append((phase, pieces)))

    def run(room: int, taken: bool) -> PieceChains:
        """With room for the tables of so many traits beside everybody's products, which somebody else may have ``taken`` after the first read."""
        broker = MemoryBroker({HOST: everybody_s + room * own})
        monkeypatch.setattr(piece_sweeps, "current_broker", lambda: broker)
        chains = chains_over(problems[0], parts, [0, 1, 2], adjusted, sets=range(6), passes=2, seed=3)
        for turn in range(3):
            if taken and turn == 1:
                broker.reserve(HOST, room * own, "something that a fit can't do without")
            read(chains, problems[0], np.ones(6))
        return chains

    kept = run(3, False)
    assert not again
    for room, taken, pieces in ((0, False, 3), (1, False, 2), (3, True, 3)):
        assert_same(run(room, taken), kept)
        assert again == [("tables_again", pieces)] * 2
        again.clear()


def test_records_that_none_of_a_trait_s_people_carries_leave_its_posterior_alone() -> None:
    """One trait, measured in a quarter of the people. Among them one record is the same for everybody that is a copy of an acting one among the others, and one has all its few carriers
    elsewhere. Both keep their law, and the trait has the posterior of the other records."""
    rng, samples, count = np.random.default_rng(8), 1_600, 12
    quarter, codes = np.arange(samples) % 4 == 0, rng.integers(-60, 61, (8, samples)).astype(np.int8)
    codes[5] = np.where(quarter, 7, codes[4])
    codes[6] = np.where(np.isin(np.arange(samples), [1, 2, 3, 5, 6, 7]), 0, -60)
    outcome = (codes.T - codes.mean(axis=1)) / codes.std(axis=1) @ np.array([0.3, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0])
    outcome += rng.standard_normal(samples)
    adjusted, problems, parts = in_part(codes, outcome, quarter[:, None].astype(np.float64), count)
    assert problems[0]["squares"][[5, 6], 0].tolist() == [0.0, 0.0] and np.all(problems[0]["squares"][[0, 1, 2, 3, 4, 7], 0] > 0.0)
    have_their_posteriors(adjusted, problems, parts, count)


def ancestry_problem(seed: int, samples: int = 400) -> dict:
    """Eight records in four blocks of two, whose frequencies differ between two ancestries, which the covariates know: they explain about half of every record, and two records
    that are independent within each ancestry correlate at about .5 over all people. A second trait has people of unequal weight."""
    rng = np.random.default_rng(seed)
    ancestry = rng.random(samples) < 0.5
    codes = [np.clip(np.rint(rng.normal(0.0, 18.0, (2, samples)) + way * np.where(ancestry, 18.0, -18.0)), -60, 60).astype(np.int8) for way in (1.0, -1.0, 1.0, 1.0)]
    codes[0][1] = np.where(rng.random(samples) < 0.8, codes[0][0], codes[0][1])
    means, scales = [own.mean(axis=1) for own in codes], [own.std(axis=1) for own in codes]
    group, sign = np.arange(8), np.where(np.arange(8) % 3 == 2, -1.0, 1.0)
    records = np.concatenate([(own.T - middle) / scale for own, middle, scale in zip(codes, means, scales)], axis=1)
    covariates = np.column_stack([np.ones(samples), ancestry + rng.normal(0.0, 0.05, samples), rng.standard_normal(samples)])
    outcome = records @ np.array([0.2, 0.0, 0.15, 0.0, 0.0, -0.15, 0.0, 0.1]) + 0.5 * ancestry + rng.standard_normal(samples)
    masks = np.stack([np.ones(samples), np.sqrt(rng.uniform(0.7, 1.3, samples))])
    whole = [np.column_stack([records * sign, outcome]) * mask[:, None] for mask in masks]
    factors = [covariate_whitener(np, covariates * mask[:, None]) for mask in masks]
    left = [values - (basis := covariates * mask[:, None] @ factor) @ (basis.T @ values) for values, mask, factor in zip(whole, masks, factors)]
    chances = np.array([[0.7, 0.2, 0.1], [0.5, 0.3, 0.2]])
    return dict(
        tiles=[CodeBlockTile(own, middle, scale, np, 1 << 24) for own, middle, scale in zip(codes, means, scales)], bounds=[(first, first + 2) for first in range(0, 8, 2)],
        member_blocks=[np.arange(first, first + 2) for first in range(0, 8, 2)], group=group, sign=sign, classes=np.arange(8) % 2, covariates=covariates, masks=masks, factors=factors,
        projected=[values[:, :-1] for values in left], residuals=np.stack([values[:, -1] for values in left]), grid=np.log(np.broadcast_to([1e-4, 1e-2, 0.1], (2, 2, 3))).copy(),
        log_density=np.log(np.broadcast_to(chances, (2, 2, 3))).copy(), log_scale=rng.normal(0.0, 0.3, (8, 2)), squares=np.column_stack([np.sum(values[:, :-1] ** 2, axis=0) for values in left]),
        noise=np.array([0.9, 1.1]), records=records * sign,
    )


@pytest.mark.parametrize("blocks", [4, 1], ids=["four pieces", "one piece"])
def test_records_that_follow_the_covariates_have_the_posterior_of_what_these_leave(blocks: int) -> None:
    """Means, second moments and the variance of people's scores, for two traits beside each other. The second one's people have weights of their own."""
    problem, count = ancestry_problem(3), 16
    if blocks == 1:
        joined = [np.concatenate([getattr(tile.host_codes, name) for tile in problem["tiles"]]) for name in ("means", "scales")]
        codes = np.rint(problem["records"] * problem["sign"] * joined[1] + joined[0]).T.astype(np.int8)
        problem |= {"tiles": [CodeBlockTile(codes, *joined, np, 1 << 24)], "bounds": [(0, 8)], "member_blocks": [np.arange(8)]}
    pieces = Pieces(problem["member_blocks"])
    chains = chains_over(problem, [chains_of(part_of(problem, model, pieces), count) for model in range(2)], [0, 1], sets=range(2 * count), passes=4, seed=7)
    noise, scores = np.repeat(problem["noise"], count), problem["records"][:50]
    squares, means = np.zeros((2 * count, 50)), np.zeros((2 * count, 50))
    for turn in range(1_300):
        if turn == 100:
            chains.restart()
        read(chains, problem, noise)
        if turn >= 100:
            score = chains.effect @ scores.T
            squares, means = squares + score**2 / 1_200, means + score / 1_200
    found = dict(zip(SUMS, np.moveaxis(chains.averages(), 1, 0)))
    for model in range(2):
        own, alone = slice(model * count, (model + 1) * count), {name: problem[name][[model]] for name in ("noise", "residuals", "grid", "log_density")}
        _evidence, wanted = exact(problem | alone | {"projected": [problem["projected"][model]], "log_scale": problem["log_scale"][:, [model]]})
        seen = {"mean": found["mean"][own], "second moment": found["variance"][own] + found["square of the mean"][own]}
        checks = [(name, values, wanted[name]) for name, values in seen.items()]
        checks.append(("scores", squares[own] - means[own] ** 2, np.einsum("ij,jk,ik->i", scores, wanted["together"], scores)))
        for name, values, expected in checks:
            error = values.std(axis=0, ddof=1) / np.sqrt(count)
            assert np.all(np.abs(values.mean(axis=0) - expected) <= 5.0 * error + 0.004 * np.max(np.abs(expected))), (model, name, values.mean(axis=0), expected, error)
            assert np.max(error) < 0.05 * np.max(np.abs(expected)), (model, name, error)


def assert_residuals(problem: dict, models: np.ndarray, chains: PieceChains, residuals: np.ndarray) -> None:
    for chain, (model, effect) in enumerate(zip(models, chains.states(), strict=True)):
        expected = problem["residuals"][model] - problem["projected"][model] @ effect
        np.testing.assert_allclose(residuals[chain], expected, atol=1e-6 * np.linalg.norm(expected))


def test_residuals_are_those_of_the_effects_as_they_are_held(monkeypatch: pytest.MonkeyPatch) -> None:
    """From the means a chain starts at, with people's weights, and with covariates that its table knows nothing of."""
    monkeypatch.setattr(piece_sweeps, "PIECE", 50)
    problem = made(12)
    pieces, rng, parts = Pieces(problem["member_blocks"]), np.random.default_rng(13), []
    for model in range(3):
        mean = rng.normal(0.0, 0.1, problem["group"].size)
        parts.append(chains_of(part_of(problem, model, pieces, mean, problem["residuals"][model] - problem["projected"][model] @ mean), 2))
    chains, models = chains_over(problem, parts, [0, 1, 2], sets=range(6), passes=3, seed=1), np.repeat(np.arange(3), 2)
    for _turn in range(2):
        assert_residuals(problem, models, chains, read(chains, problem, problem["noise"][models]))
    assert not np.array_equal(chains.effect[0], chains.effect[1])
    # Only some pieces move.
    chains.restart()
    before, moved = chains.states().copy(), np.isin(np.arange(pieces.members.size), np.concatenate([pieces.members[slice(*pieces.bounds[own : own + 2])] for own in (1, 4)]))
    assert_residuals(problem, models, chains, read(chains, problem, problem["noise"][models], [1, 4]))
    np.testing.assert_array_equal(chains.effect[:, ~moved], before[:, ~moved])
    assert np.all(chains.effect[:, moved] != before[:, moved])
    assert np.isnan(chains.averages()[..., ~moved]).all() and np.isfinite(chains.averages()[..., moved]).all()
    # All effects at once by a factor.
    before = chains.states().copy()
    chains.resize(np.linspace(0.5, 2.0, 6), problem["residuals"])
    np.testing.assert_allclose(chains.effect, np.linspace(0.5, 2.0, 6)[:, None] * before, rtol=1e-6)
    residuals = chains.residuals()
    assert_residuals(problem, models, chains, residuals)
    np.testing.assert_allclose(chains.measured(problem["residuals"]), [np.sum(residuals**2, axis=1), np.sum(residuals * problem["residuals"][models], axis=1)])
    for share in (1, 3, 100):
        rounds = chains.rounds(share)
        assert all(len(some) for some in rounds) and sorted(number for some in rounds for number in some) == list(range(len(pieces.bounds) - 1))


def assert_same(chains: PieceChains, others: PieceChains, these: slice = slice(None), those: slice = slice(None)) -> None:
    for name in ("effect", "sums", "sizes"):
        np.testing.assert_array_equal(getattr(chains, name)[these], getattr(others, name)[those], err_msg=name)
    np.testing.assert_array_equal(chains.residuals()[these], others.residuals()[those])


def test_a_trait_s_chains_have_the_same_bits_whatever_stands_beside_them_and_on_any_number_of_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(piece_sweeps, "PIECE", 50)
    problem, workers = made(14, samples=2_500), numba.get_num_threads()
    pieces = Pieces(problem["member_blocks"])

    def run(counts: dict[int, int]) -> PieceChains:
        """So many chains of each trait."""
        total = sum(counts.values())
        chains = chains_over(problem, [chains_of(part_of(problem, trait, pieces), count) for trait, count in counts.items()], list(counts), sets=range(total), passes=2, seed=3)
        for _turn in range(2):
            read(chains, problem, np.repeat(problem["noise"][list(counts)], list(counts.values())))
        return chains

    several = run({2: 4, 0: 7, 1: 3})
    assert_same(run({0: 3}), several, those=slice(4, 7))
    assert_same(run({1: 3}), several, those=slice(11, 14))
    numba.set_num_threads(1)
    try:
        assert_same(run({2: 4, 0: 7, 1: 3}), several)
    finally:
        numba.set_num_threads(workers)


def test_a_trait_s_chains_have_the_same_bits_beside_one_with_more_covariates() -> None:
    problem, rng = linked_problem(2), np.random.default_rng(16)
    samples = problem["covariates"].shape[0]
    covariates = np.column_stack([np.ones(samples), rng.standard_normal((samples, 70))])
    chosen = np.stack([np.arange(71) < 37, np.ones(71, dtype=bool)])
    adjusted = [own for own, _coefficients in shared_covariates(covariates, chosen, np.ones((samples, 2), dtype=bool))]
    pieces = Pieces(problem["member_blocks"])

    def run(traits: list[int]) -> PieceChains:
        parts = [adjusting(problem, adjusted[trait], pieces, 3) for trait in traits]
        chains = chains_over(problem, parts, traits, adjusted, sets=range(3 * len(traits)), passes=2, seed=9)
        for _turn in range(2):
            read(chains, problem, np.repeat(problem["noise"], 3 * len(traits)))
        return chains

    assert_same(run([0]), run([0, 1]), those=slice(0, 3))


def in_one_read(source: Source, problem: dict, wanted: list[tuple]) -> None:
    """``wanted``: chains, their noise and the pieces that move."""
    work = piece_chains.one_read(source, [(*own, None) for own in wanted])
    for (start, stop), tile in zip(problem["bounds"], problem["tiles"], strict=True):
        work.block(start, stop, tile, {}, {})
    work.answers()


def test_fits_that_share_a_read_are_drawn_as_one_set_and_have_the_bits_that_each_has_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Also where they don't move the same pieces, and where one has read by itself in between."""
    monkeypatch.setattr(piece_sweeps, "PIECE", 50)
    problem, counts, drawn, launched = made(14, samples=2_500), [3, 4, 2], list[int](), piece_chains.launch
    pieces = Pieces(problem["member_blocks"])
    numbers = list(range(len(pieces.bounds) - 1))
    moving = [[None, None, numbers[::2]], [numbers[1:], None, None], [None, None, None]]

    def launch(kernel, first, *arguments):
        if kernel is piece_chains._draw:
            drawn.append(first.size)  # the chains
        return launched(kernel, first, *arguments)

    def begun(trait: int, source: Source, passes: int = 2) -> PieceChains:
        return chains_over(problem, [chains_of(part_of(problem, trait, pieces), counts[trait])], [trait], source=source, sets=range(counts[trait]), passes=passes, seed=3)

    def noise(trait: int) -> np.ndarray:
        return np.full(counts[trait], problem["noise"][trait])

    alone, source = [begun(trait, Source()) for trait in range(3)], Source()
    for trait, chains in enumerate(alone):
        for those in moving[trait]:
            read(chains, problem, noise(trait), those)
    together = [begun(trait, source) for trait in range(3)]
    monkeypatch.setattr(piece_chains, "launch", launch)
    for turn, sets in enumerate(([[0, 1, 2]], [[0, 1], [2]], [[0, 1, 2]])):
        for traits in sets:
            in_one_read(source, problem, [(together[trait], noise(trait), moving[trait][turn]) for trait in traits])
    for chains, others in zip(alone, together, strict=True):
        assert_same(chains, others)
        np.testing.assert_array_equal(chains.visits, others.visits)
    assert len(numbers) > 2 and drawn == [5, *[9] * (len(numbers) - 1), *[7] * len(numbers), *[2] * len(numbers), *(9 if number % 2 == 0 else 6 for number in numbers)]
    # One with other passes is a set of its own, and both sets pass a piece before the next one comes.
    other, by_itself = begun(1, source, passes=3), begun(1, Source(), passes=3)
    drawn.clear()
    in_one_read(source, problem, [(chains, noise(trait), None) for chains, trait in ((together[0], 0), (other, 1), (together[2], 2))])
    assert drawn == [5, 4] * len(numbers) and len(numbers) > len(problem["bounds"])
    for chains, others, trait in ((alone[0], together[0], 0), (by_itself, other, 1), (alone[2], together[2], 2)):
        read(chains, problem, noise(trait))
        assert_same(chains, others)
    # A set has a largest size, and a fit goes into the first that has room for it.
    monkeypatch.setattr(piece_chains, "_TOGETHER", 6)
    assert [[together.index(own) for own in those] for those in piece_chains._alike(together)] == [[0, 2], [1]]
    assert [piece_chains.widest_set(chains, fits) for chains, fits in ((3, 1), (3, 2), (4, 9), (7, 2))] == [3, 6, 6, 7]


def test_fits_with_other_covariates_and_people_have_their_own_bits_in_one_set() -> None:
    problem, rng = linked_problem(2), np.random.default_rng(16)
    samples = problem["covariates"].shape[0]
    covariates = np.column_stack([np.ones(samples), rng.standard_normal((samples, 70))])
    adjusted = [own for own, _coefficients in shared_covariates(covariates, np.stack([np.arange(71) < 37, np.ones(71, dtype=bool)]), np.ones((samples, 2), dtype=bool))]
    pieces, noise = Pieces(problem["member_blocks"]), np.repeat(problem["noise"], 3)

    def begun(trait: int, source: Source) -> PieceChains:
        return chains_over(problem, [adjusting(problem, adjusted[trait], pieces, 3)], [trait], {trait: adjusted[trait]}, source=source, sets=range(3), passes=2, seed=9)

    alone, source = [begun(trait, Source()) for trait in range(2)], Source()
    together = [begun(trait, source) for trait in range(2)]
    assert len(piece_chains._alike(together)) == 1
    for _turn in range(2):
        for chains in alone:
            read(chains, problem, noise)
        in_one_read(source, problem, [(chains, noise, None) for chains in together])
    for chains, others in zip(alone, together, strict=True):
        assert_same(chains, others)


class Tiled(Source):
    """The tiles of a ``problem`` to be read."""

    def __init__(self, problem: dict) -> None:
        self.array_module, self.sample_count, self.variant_count, self.block_bounds = np, problem["masks"].shape[1], problem["bounds"][-1][1], problem["bounds"]
        self._tiles = problem["tiles"]

    def blocks(self):
        for (start, stop), tile in zip(self.block_bounds, self._tiles, strict=True):
            yield start, stop, tile


@pytest.mark.parametrize("piece", range(6))
def test_a_shared_read_that_breaks_off_is_done_again_from_where_it_was(monkeypatch: pytest.MonkeyPatch, piece: int) -> None:
    """Two fits have no memory left in the middle of moving a piece. Each then reads by itself, and has the bits of a fit whose reads all went well."""
    monkeypatch.setattr(piece_sweeps, "PIECE", 3)
    problem, moved, launched = linked_problem(3), list[int](), piece_sweeps.launch
    pieces, noise = Pieces(problem["member_blocks"]), np.repeat(problem["noise"], 4)

    def launch(kernel, image, *arguments):
        if kernel is piece_sweeps._move:
            moved.append(image.shape[1])
            if len(moved) == piece + 1:
                raise MemoryError
        return launched(kernel, image, *arguments)

    def reading(source: Source, trait: int) -> PieceChains:
        chains = chains_over(problem, [chains_of(part_of(problem, 0, pieces), 4)], [trait], source=source, sets=[0, 0, 1, 1], passes=2, seed=5)
        for _turn in range(3):
            chains.read(noise)
        return chains

    whole, found = [reading(Tiled(problem), trait) for trait in range(2)], dict[int, PieceChains]()
    monkeypatch.setattr(piece_sweeps, "launch", launch)
    side_by_side(Tiled(problem), range(2), 2, lambda trait, seat: found.update({trait: reading(seat, trait)}))
    assert moved == [8] * (piece + 1) + [4] * 2 * (3 - piece % 3) + [8] * 3 * (2 - piece // 3)
    for trait, chains in enumerate(whole):
        assert_same(found[trait], chains)
        np.testing.assert_array_equal(found[trait].visits, chains.visits)
        assert_residuals(problem, np.zeros(4, dtype=np.int64), chains, chains.residuals())


def test_a_set_has_the_sums_of_its_chains() -> None:
    problem = made(15)
    pieces, found = Pieces(problem["member_blocks"]), []
    for sets in ([0, 1, 2, 3], [0, 1, 0, 1]):
        chains = chains_over(problem, [chains_of(part_of(problem, 1, pieces), 4)], [1], sets=sets, passes=3, seed=4)
        for _turn in range(3):
            read(chains, problem, np.full(4, problem["noise"][1]))
        found.append(chains)
    each, pairs = found
    assert np.all(each.visits == 9) and np.all(pairs.visits == 18)
    np.testing.assert_allclose(pairs.sums, each.sums[:2] + each.sums[2:], rtol=1e-12, atol=1e-12 * np.max(np.abs(each.sums)))


def test_the_passes_before_count_for_no_sum() -> None:
    """In the first piece, for the next one's products follow from how many passes went before it."""
    problem = made(17)
    pieces, noise = Pieces(problem["member_blocks"]), np.full(2, problem["noise"][0])
    two, three, last = (
        chains_over(problem, [chains_of(part_of(problem, 0, pieces), 2)], [0], sets=range(2), before=before, passes=passes, seed=8) for before, passes in ((0, 2), (0, 3), (2, 1))
    )
    for chains in (two, three, last):
        read(chains, problem, noise)
    np.testing.assert_array_equal(last.effect, three.effect)
    assert np.all(last.visits == 1) and np.all(three.visits == 3)
    first = pieces.members[: pieces.bounds[1]]
    np.testing.assert_allclose(last.sums[..., first], three.sums[..., first] - two.sums[..., first], atol=1e-12 * np.max(np.abs(three.sums)))


def test_a_chance_to_act_is_a_weight_of_the_nodes_that_do() -> None:
    """The same law with a class for every member, whose nodes have the chance in their weights."""
    problem, chance, acts = linked_problem(3), np.linspace(0.05, 0.9, 8), np.array([False, True, True])
    pieces, options = Pieces(problem["member_blocks"]), {"sets": range(3), "passes": 3, "seed": 7}
    chains = chains_over(problem, [chains_of(part_of(problem, 0, pieces), 3)], [0], **options)
    chains.laws[0] = chains.laws[0]._replace(acting=chance, acts=acts)
    own = problem["log_density"][:, problem["classes"]] + np.where(acts, np.log(chance)[:, None], np.log1p(-chance)[:, None])
    other = chains_over(
        problem, [chains_of(part_of(problem | {"classes": np.arange(8), "log_density": own, "grid": problem["grid"][:, problem["classes"]]}, 0, pieces), 3)], [0], **options,
    )
    for _turn in range(5):
        for each in (chains, other):
            read(each, problem, np.repeat(problem["noise"], 3))
    np.testing.assert_allclose(chains.effect, other.effect, rtol=1e-4)


def test_chains_go_on_elsewhere_to_the_bit() -> None:
    """Also after all effects have changed their size, which is then in the law as well as in the chains."""
    problem = made(16)
    pieces, noise, factors = Pieces(problem["member_blocks"]), np.full(3, problem["noise"][2]), np.full(3, 1.25)
    here, there, plain = (chains_over(problem, [chains_of(part_of(problem, 2, pieces), 3)], [2], sets=range(3), passes=2, seed=6) for _place in range(3))
    for _turn in range(2):
        read(here, problem, noise)
    here.resize(factors, problem["residuals"][[2]])
    held = here.held()
    there.go_on(**held)
    plain.go_on(**held | {"sizes": np.zeros(3)})
    plain.laws[2] = plain.laws[2]._replace(log_scale=plain.laws[2].log_scale + here.sizes[0])
    for chains in (here, there, plain):
        read(chains, problem, noise)
    assert_same(here, there)
    np.testing.assert_array_equal(here.effect, plain.effect)


def test_exponentials_are_right_to_the_last_digits_of_single_precision() -> None:
    values = np.concatenate([-np.geomspace(1e-30, 87.0, 5_001), [0.0, -5_000.0, -np.inf]]).astype(np.float32)
    found = values.copy()
    piece_chains._exponentials(found, np.empty(values.size, dtype=np.float32))
    np.testing.assert_allclose(found[:-2], np.exp(values[:-2].astype(np.float64)), rtol=3.0 * np.finfo(np.float32).eps)
    assert np.all((0.0 <= found[-2:]) & (found[-2:] < 1e-37))


@pytest.mark.parametrize("omega", [1e-9, 1.0, 1e5])
@pytest.mark.parametrize("pull", [0.0, 1.0, -30.0, 300.0])
@pytest.mark.parametrize("log_scale", [-9.0, 0.0, 9.0])
def test_a_law_in_single_precision_is_the_law(omega: float, pull: float, log_scale: float) -> None:
    grid, density, scratch = np.linspace(-24.0, 2.0, 67), np.log(np.random.default_rng(6).dirichlet(np.ones(67))), np.empty((5, 67))
    piece_sweeps._nodes(omega, log_scale, density, grid, scratch)
    h = pull * np.sqrt(omega)
    _top, mean, variance = piece_sweeps._law(h, omega, scratch)
    terms = np.empty((1, len(piece_chains._TERMS), 72), dtype=np.float32)
    piece_chains._lay_out(np.array([omega]), np.array([log_scale]), np.zeros(1, dtype=np.uint8), density[None], grid[None], np.ones(67, dtype=np.bool_), np.zeros(1), np.zeros(1), 67, 1.0, terms, np.empty(1))
    weights, powers = np.empty(72, dtype=np.float32), np.empty(72, dtype=np.float32)
    _total, middle, spread = piece_chains._weigh(np.float32(0.5 * pull * pull), *terms[0], weights, powers)
    np.testing.assert_allclose(weights[:67] / weights.sum(), scratch[3] / scratch[3].sum(), atol=1e-5 + 1e-7 * pull * pull)
    assert not weights[67:].any()
    # A digit of half the squared pull is one of the exponent.
    within = 1e-5 + 1e-7 * pull * pull
    assert abs(h / omega * middle - mean) <= within * (abs(mean) + np.sqrt(variance))
    assert abs((middle + pull * pull * spread) / omega - variance) <= within * variance


@pytest.mark.parametrize("half", [0.0, 1e6, 1e10, 1e14])
def test_a_record_that_a_trait_s_people_lack_keeps_its_law(half: float) -> None:
    """Its x'x is 0 and its x'r what rounding leaves, so h^2 / (2 omega) can be anything. The slopes are those of the law alone: the mean of its rates."""
    grid, density, rates = np.linspace(-24.0, 2.0, 64), np.random.default_rng(7).dirichlet(np.ones(64)), np.linspace(-1.0, 3.0, 64)
    terms, least = np.empty((1, len(piece_chains._TERMS), 64), dtype=np.float32), np.empty(1)
    piece_chains._lay_out(np.zeros(1), np.zeros(1), np.zeros(1, dtype=np.uint8), np.log(density)[None], grid[None], np.ones(64, dtype=np.bool_), np.zeros(1), np.zeros(1), 64, 1.0, terms, least)
    weights, seen = np.empty(64, dtype=np.float32), np.zeros((2, 64), dtype=np.float32)
    total, middle, _spread = piece_chains._weigh(np.float32(half), *terms[0], weights, np.empty(64, dtype=np.float32))
    np.testing.assert_allclose(weights / total, density, atol=1e-6)
    np.testing.assert_allclose(middle / piece_chains._LEAST, density @ np.exp(grid), rtol=1e-5)
    piece_chains._count_in(weights, np.float32(1.0 / total), np.float32(2.0 * half / total), seen)
    np.testing.assert_allclose(piece_chains._slope(rates, np.ones(64), least[0], terms[0, 1], terms[0, 2], seen), density @ rates, rtol=1e-5, atol=1e-5)


def test_nodes_are_drawn_as_often_as_their_weights_say() -> None:
    weights = np.array([0.1, 0.0, 0.3, 0.05, 0.0, 0.02, 0.03, 0.1, 0.2, 0.05, 0.15, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    drawn = [piece_chains._drawn_node(weights, (at + 0.5) / 20_000) for at in range(20_000)]
    np.testing.assert_allclose(np.bincount(drawn, minlength=16) / 20_000, weights, atol=2e-4)


def test_no_node_without_a_weight_is_drawn_from_what_rounding_leaves_over() -> None:
    """A lane whose sum in single precision is above that of its weights, and a number between the two: the walk used to end at the lane's last place, whatever its weight."""
    weights, tiny = np.zeros(24, dtype=np.float32), np.finfo(np.float32).tiny
    weights[[0, 8]], weights[16:] = (1.0, 1.5 * 2.0**-24), tiny
    whole = float(weights[0] + weights[8])
    between = (1.0 - 2.0**-40) * whole
    assert between > float(weights[0]) + float(weights[8])
    for uniform in (1.0 - 2.0**-40, 1.0):
        assert piece_chains._drawn_node(weights, uniform) == 8
    assert piece_chains._drawn_node(weights, 0.0) == 0
    rng = np.random.default_rng(6)
    for _law in range(2_000):
        weights = np.where(rng.random(40) < 0.6, tiny, np.exp(rng.normal(0.0, 6.0, 40))).astype(np.float32)
        lanes = weights.reshape(-1, 8)
        reached = np.concatenate([before + np.cumsum(lane, dtype=np.float32).astype(np.float64) for lane, before in zip(lanes.T, np.concatenate([[0.0], np.cumsum(lanes.sum(axis=0, dtype=np.float32), dtype=np.float64)]))])
        for at in reached / reached[-1]:
            for uniform in (np.nextafter(at, 0.0), min(at, 1.0), min(np.nextafter(at, 2.0), 1.0)):
                assert weights[piece_chains._drawn_node(weights, uniform)] > tiny


@pytest.mark.parametrize("moving", [None, [1]])
def test_chains_go_on_within_a_read_after_any_of_its_blocks(moving: list[int] | None) -> None:
    """Others take on what they hold after a block: the rest of that read and the next ones are the same to the bit."""
    problem, count = linked_problem(3), 4
    pieces, noise, blocks = Pieces(problem["member_blocks"]), np.repeat(problem["noise"], count), list(zip(problem["bounds"], problem["tiles"], strict=True))

    def chains() -> PieceChains:
        return chains_over(problem, [chains_of(part_of(problem, 0, pieces), count)], [0], sets=[0, 0, 1, 1], passes=3, seed=5)

    def after(own: PieceChains) -> dict[str, np.ndarray]:
        read(own, problem, noise, moving)
        read(own, problem, noise)
        return own.held()

    whole = chains()
    read(whole, problem, noise)
    expected = after(whole)
    for stop in range(len(blocks)):
        stopped, other = chains(), chains()
        read(stopped, problem, noise)
        stopped.begin(noise, moving)
        for (start, _stop), tile in blocks[: stop + 1]:
            stopped.step(start, tile)
        other.go_on(**deepcopy(stopped.held()))
        found = after(other)
        assert found.keys() == expected.keys() and "midway" not in found
        for name, values in expected.items():
            np.testing.assert_array_equal(found[name], values)
