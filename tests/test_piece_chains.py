"""The chains over pieces (``piece_chains``) against a posterior that is small enough to be summed over all its nodes."""
from __future__ import annotations

import tracemalloc
from copy import deepcopy
from types import SimpleNamespace

import numba
import numpy as np
import pytest
from scipy import stats

from sv_pgs import exponentials, lanes, piece_chains, piece_sweeps, visits
from sv_pgs.code_products import CodeBlockTile
from sv_pgs.compiled import compiled
from sv_pgs.covariates import Adjusted, covariate_whitener, shared_covariates
from sv_pgs.memory_broker import HOST, MemoryBroker
from sv_pgs.piece_chains import Model, PieceChains, chains_bytes, explained_bytes
from sv_pgs.piece_sweeps import PIECE, Pieces, half_bytes
from sv_pgs.posterior_chains import _factor, rescaled
from sv_pgs.shared_codes import SharedCodes
from sv_pgs.side_by_side import side_by_side
from sv_pgs.visits import SUMS, Law, Laws
from tests.test_piece_sweeps import Source, made


def linked_problem(seed: int, ancestry: bool = False, samples: int = 400) -> dict:
    """Eight members: a record and a near copy; a record and a near copy of its negative; one that doesn't vary; two in a block of their own; and after them, in the first
    block, the first record's negative, a member of its tie group. So the pieces' order isn't the members'. The first and the fourth record have an effect. With ``ancestry`` the records of the first block, one of the second and the outcome follow a
    covariate, and what is linked for that alone isn't linked beside it. The blocks' ``tiles`` are of the same codes, as a fit's on processors are, and those ``apart`` each of its own."""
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
    chances, together = np.array([[0.9, 0.07, 0.03], [0.6, 0.3, 0.1]]), SharedCodes.of(np.concatenate(blocks))
    return dict(
        tiles=[CodeBlockTile.from_rows(together, rows, middle, scale) for rows, middle, scale in zip((np.arange(5), np.arange(5, 7)), means, scales)], bounds=[(0, 5), (5, 7)],
        apart=[CodeBlockTile(codes, middle, scale, np, 1 << 24) for codes, middle, scale in zip(blocks, means, scales)],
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


def model_of(problem: dict, number: int = 0, mean: np.ndarray | None = None) -> Model:
    """The problem's model of this ``number``, which begins at the ``mean`` or without effects."""
    law = Law(problem["log_density"][number], problem["grid"][number], problem["log_scale"][:, number], classes=problem["classes"].astype(np.uint8))
    residual = problem["residuals"][number] - (0.0 if mean is None else problem["projected"][number] @ mean)
    return Model(Adjusted.alone(problem["covariates"]), problem["masks"][number], residual, problem["factors"][number], problem["squares"][:, number], law, effect=mean)


def adjusting(problem: dict, own: Adjusted) -> Model:
    """The problem's first model as one that adjusts for ``own``."""
    factor = covariate_whitener(np, own.own * problem["masks"][0][:, None])
    return model_of(problem | {"factors": [factor]})._replace(adjusted=own)


def chains_over(problem: dict, models: dict[int, tuple[Model, int]], source: Source | None = None, **options) -> PieceChains:
    """So many chains of each trait's model, in the order in which these are named."""
    names = np.array([(trait, chain) for trait, (_model, count) in models.items() for chain in range(count)])
    given = {trait: model for trait, (model, _count) in models.items()}
    return PieceChains(source or Source(), Pieces(problem["member_blocks"]), problem["group"], problem["sign"], given, names=names, **options)


def in_one_read(source: Source, problem: dict, wanted: list[tuple]) -> list[np.ndarray]:
    """``wanted``: chains, their noise and the pieces that move, None for all. Returns the residuals of each."""
    work = piece_chains.one_read(source, [(*own, None) for own in wanted])
    for (start, stop), tile in zip(problem["bounds"], problem["tiles"], strict=True):
        work.block(start, stop, tile, {}, {})
    return work.answers()


def read(chains: PieceChains, problem: dict, noise: np.ndarray, moving: list[int] | None = None) -> np.ndarray:
    residuals, = in_one_read(chains._source, problem, [(chains, noise, moving)])
    return residuals


@pytest.mark.parametrize("ancestry", [False, True])
def test_chains_have_the_posterior_s_moments(ancestry: bool) -> None:
    """Also where records are copies of each other or nearly so, with either sign, and where one doesn't vary. And the slopes are those of the evidence."""
    problem, count = linked_problem(1, ancestry), 16
    noise = np.repeat(problem["noise"], count)
    assert Pieces(problem["member_blocks"]).members.tolist() == [0, 1, 2, 3, 4, 7, 5, 6]
    chains = chains_over(problem, {0: (model_of(problem), count)}, sets=range(count), passes=4, seed=5, numbers=2)
    # Two numbers that a law could be made of: how much more often the last two nodes come up, and one that widens the first and narrows the last.
    rates, stretches = np.array([[0.0, 1.0, 0.5], [-0.3, 0.0, 0.2]]), np.array([[0.0, 0.0, 0.0], [1.0, 0.0, -0.5]])
    chains.laws[0] = chains.laws[0]._replace(rates=rates, stretches=stretches)
    for turn in range(1_600):
        if turn == 100:
            chains.restart()
        read(chains, problem, noise)
    assert chains.visits.tolist() == [6_000] * 8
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
    noise, random = np.repeat(problem["noise"], count), np.random.default_rng(3)
    chains = chains_over(problem, {0: (model_of(problem), count)}, sets=range(count), passes=2, seed=5)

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
    there (``fit_memory.once_bytes``), kernels are compiled for some numbers of columns alone, and the source's tables are there afterwards. To make one takes room for every processor, with
    many of them more than the beginning of a read does."""
    samples, few, many, source = 20_000, 80, 160, Source()
    problem = linked_problem(1, samples=samples)
    model = model_of(problem)

    def most(count: int) -> tuple[int, int]:
        tracemalloc.start()
        try:
            chains = chains_over(problem, {0: (model, count)}, source=source, sets=2 * np.arange(count) // count, passes=1, seed=1)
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


def test_a_trait_s_chains_keep_nothing_by_record_but_their_effects() -> None:
    """All else is the fit's own: the model's arrays, the records' columns and their signs."""
    records = 200_000
    problem = dict(
        member_blocks=[np.arange(records)], group=np.arange(records), sign=np.ones(records), covariates=np.ones((4, 1)), masks=np.ones((1, 4)), residuals=np.zeros((1, 4)), factors=[np.full((1, 1), 0.5)],
        squares=np.full((records, 1), 4.0), classes=np.zeros(records, dtype=np.int64), grid=np.zeros((1, 1, 1)), log_density=np.zeros((1, 1, 1)), log_scale=np.zeros((records, 1)),
    )
    model, pieces, names = model_of(problem), Pieces(problem["member_blocks"]), np.array([(0, 0), (0, 1)])
    tracemalloc.start()
    try:
        chains = PieceChains(Source(), pieces, problem["group"], problem["sign"], {0: model}, names=names, sets=[0, 0], passes=1, seed=1)
        held = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
    assert chains.effect.nbytes <= held < chains.effect.nbytes + records


def named(row: np.ndarray) -> np.ndarray:
    """The partners in a row of ``links``."""
    return np.flatnonzero(np.unpackbits(row.view(np.uint8), bitorder="little"))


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
        tiles=[CodeBlockTile(codes, middle, scale, np, 1 << 24)], bounds=[(0, 4)], member_blocks=[np.arange(4)], group=np.arange(4), sign=np.ones(4), classes=np.zeros(4, dtype=np.int64), covariates=covariates,
        masks=np.ones((1, samples)), residuals=rng.standard_normal((1, samples)), grid=np.zeros((1, 1, 1)), log_density=np.zeros((1, 1, 1)), log_scale=np.zeros((4, 1)),
        squares=np.full((4, 1), float(samples)),
    )
    models = [
        adjusting(problem | dict(masks=people[None].astype(np.float64), residuals=problem["residuals"] * people), own) for own, people in zip(adjusted, training.T, strict=True)
    ]
    wanted = [{(2, 3)}, {(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)}, {(2, 3)}]
    beside_ancestry = 1.0 - np.corrcoef(side, codes)[0, 1:] ** 2
    for traits in ([0], [1], [2], [0, 1], [1, 0], [2, 1], [1, 2, 0]):
        chains = chains_over(problem, {trait: (models[trait], 1) for trait in traits}, sets=range(len(traits)), passes=1, seed=1)
        read(chains, problem, np.ones(len(traits)))
        assert len(set(chains._by_trait)) == len(traits) and len({id(own.tables) for own in chains._by_trait}) == len({trait == 2 for trait in traits})
        for trait, own in zip(sorted(traits), chains._by_trait, strict=True):
            np.testing.assert_allclose(own.left, beside_ancestry if trait == 0 else np.ones(4), rtol=1e-9)
            (linked, partners), = own.links.values()
            assert linked.nbytes + partners.nbytes + own.load.nbytes + own.left.nbytes <= explained_bytes(4, own.lanes, samples)
            pairs = {(int(j), int(i)) for j in linked for i in named(partners[j])}
            assert pairs == wanted[trait] | {(i, j) for j, i in wanted[trait]}


def in_part(codes: np.ndarray, outcome: np.ndarray, weights: np.ndarray) -> tuple[list[dict], list[Model]]:
    """Eight records in one piece, and for each trait, in which people have its column of ``weights``, the problem and its model. A record that these don't vary at has a square of 0, as the package has it."""
    middle, scale, covariates = codes.mean(axis=1), codes.std(axis=1), np.ones((codes.shape[1], 1))
    adjusted = [own for own, _coefficients in shared_covariates(covariates, np.ones((weights.shape[1], 1), dtype=bool), weights > 0.0)]
    records, problems = (codes.T - middle) / scale, []
    for own, root in zip(adjusted, np.sqrt(weights.T), strict=True):
        basis = own.own * root[:, None] @ covariate_whitener(np, own.own * root[:, None])
        design, residual = (values - basis @ (basis.T @ values) for values in (records * root[:, None], outcome * root))
        left, whole = np.sum(design**2, axis=0), np.sum((records * root[:, None]) ** 2, axis=0)
        problems.append(dict(
            tiles=[CodeBlockTile(codes, middle, scale, np, 1 << 24)], bounds=[(0, 8)], member_blocks=[np.arange(8)], group=np.arange(8), sign=np.ones(8), classes=np.zeros(8, dtype=np.int64), covariates=covariates,
            masks=root[None], projected=[design], residuals=residual[None], grid=np.log([[[1e-4, 1e-2, 0.2]]]), log_density=np.log([[[0.7, 0.2, 0.1]]]),
            log_scale=np.zeros((8, 1)), squares=np.where(left > codes.shape[1] * np.finfo(np.float64).eps * whole, left, 0.0)[:, None], noise=np.array([1.0]),
        ))
    return problems, [adjusting(problem, own) for problem, own in zip(problems, adjusted, strict=True)]


def have_their_posteriors(problems: list[dict], models: list[Model], count: int) -> None:
    """The traits' chains beside each other have the exact mean and second moment of every effect, within their own error, which is small. They have the layouts that a fit has."""
    chains = chains_over(problems[0], {trait: (model, count) for trait, model in enumerate(models)}, sets=range(len(models) * count), passes=4, seed=5, layouts=piece_chains.LAYOUTS)
    for turn in range(450):
        if turn == 50:
            chains.restart()
        read(chains, problems[0], np.ones(len(models) * count))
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
    have_their_posteriors(*in_part(codes, outcome, np.column_stack([quarter, np.ones(samples), np.where(quarter, 1.0, 0.02)])), count)


def test_two_records_that_are_the_same_have_half_of_the_effect_each() -> None:
    """Also where nothing else in their piece is linked, so that all trades are between these two. One counts the other allele, and effects are so rare that without trades a chain never brings
    theirs from one to the other."""
    rng, samples = np.random.default_rng(4), 1_600
    codes = rng.integers(-60, 61, (8, samples)).astype(np.int8)
    codes[1] = -codes[0]
    outcome = 0.3 * (codes[0] - codes[0].mean()) / codes[0].std() + rng.standard_normal(samples)
    (problem,), (model,) = in_part(codes, outcome, np.ones((samples, 1)))
    rare = dict(grid=np.log([[[1e-8, 1e-2, 0.2]]]), log_density=np.log([[[1.0 - 2e-6, 1e-6, 1e-6]]]))
    law = model.law._replace(grid=rare["grid"][0], log_density=rare["log_density"][0])
    mean = exact(problem | rare)[1]["mean"]
    assert mean[0] > 0.1 and abs(mean[0] + mean[1]) < 1e-6
    have_their_posteriors([problem | rare], [model._replace(law=law)], 12)


def test_a_trait_s_chains_have_the_same_bits_whether_its_tables_stay_or_are_made_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """For a trait that a quarter of the people lack, one that only they have, and one whose people all count by weights of their own, as a yes/no trait's do. And the log says what was made again."""
    rng, samples, again = np.random.default_rng(11), 1_600, list[tuple[str, int]]()
    quarter, codes = np.arange(samples) % 4 == 0, rng.integers(-60, 61, (8, samples)).astype(np.int8)
    codes[1] = np.where(rng.random(samples) < 0.8, codes[0], codes[1])
    outcome, own = 0.01 * codes[0] + rng.standard_normal(samples), half_bytes(8)
    problems, models = in_part(codes, outcome, np.column_stack([~quarter, quarter, rng.uniform(0.2, 1.0, samples)]))
    monkeypatch.setattr(piece_chains, "timing", lambda phase, _seconds, pieces: again.append((phase, pieces)))

    def run(room: int, taken: bool) -> PieceChains:
        """With room for the tables of so many traits, which somebody else may have ``taken`` after the first read."""
        broker = MemoryBroker({HOST: room * own})
        monkeypatch.setattr(piece_sweeps, "current_broker", lambda: broker)
        chains = chains_over(problems[0], {trait: (model, 2) for trait, model in enumerate(models)}, sets=range(6), passes=2, seed=3)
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
    problems, models = in_part(codes, outcome, quarter[:, None].astype(np.float64))
    assert problems[0]["squares"][[5, 6], 0].tolist() == [0.0, 0.0] and np.all(problems[0]["squares"][[0, 1, 2, 3, 4, 7], 0] > 0.0)
    have_their_posteriors(problems, models, count)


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
    chains = chains_over(problem, {trait: (model_of(problem, trait), count) for trait in range(2)}, sets=range(2 * count), passes=4, seed=7)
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


def test_within_a_read_the_residuals_keep_nothing_of_the_covariates() -> None:
    """The records follow the covariates, and the second trait's people have weights of their own. After every block, before the end of a read cleans them, the residuals are at right angles to the
    covariates as far as single precision goes: what comes off with each step is all that these explain of it."""
    problem, count = ancestry_problem(3), 4
    chains = chains_over(problem, {trait: (model_of(problem, trait), count) for trait in range(2)}, sets=range(2 * count), passes=4, seed=7)
    size, moved = np.sqrt(np.sum(np.square(problem["covariates"]), axis=0)), 0
    for _turn in range(3):
        work = piece_chains.one_read(chains._source, [(chains, np.repeat(problem["noise"], count), None, None)])
        for (start, stop), tile in zip(problem["bounds"], problem["tiles"], strict=True):
            before = chains._under_way.copy()
            work.block(start, stop, tile, {}, {})
            carried = chains._under_way.astype(np.float64)
            moved += not np.array_equal(before, chains._under_way)
            assert np.max(np.abs(problem["covariates"].T @ carried) / np.outer(size, np.sqrt(np.sum(carried**2, axis=0)))) < 1e-5
        work.answers()
    assert moved == 3 * len(problem["bounds"])


def assert_residuals(problem: dict, models: np.ndarray, chains: PieceChains, residuals: np.ndarray) -> None:
    for chain, (model, effect) in enumerate(zip(models, chains.states(), strict=True)):
        expected = problem["residuals"][model] - problem["projected"][model] @ effect
        np.testing.assert_allclose(residuals[chain], expected, atol=1e-6 * np.linalg.norm(expected))


def test_residuals_are_those_of_the_effects_as_they_are_held(monkeypatch: pytest.MonkeyPatch) -> None:
    """From the means a chain starts at, with people's weights, and with covariates that its table knows nothing of."""
    monkeypatch.setattr(piece_sweeps, "PIECE", 50)
    problem = made(12)
    pieces, rng = Pieces(problem["member_blocks"]), np.random.default_rng(13)
    begun = {trait: (model_of(problem, trait, rng.normal(0.0, 0.1, problem["group"].size)), 2) for trait in range(3)}
    chains, models = chains_over(problem, begun, sets=range(6), passes=3, seed=1), np.repeat(np.arange(3), 2)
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

    def run(counts: dict[int, int]) -> PieceChains:
        """So many chains of each trait."""
        total = sum(counts.values())
        chains = chains_over(problem, {trait: (model_of(problem, trait), count) for trait, count in counts.items()}, sets=range(total), passes=2, seed=3)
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

    def run(traits: list[int]) -> PieceChains:
        chains = chains_over(problem, {trait: (adjusting(problem, adjusted[trait]), 3) for trait in traits}, sets=range(3 * len(traits)), passes=2, seed=9)
        for _turn in range(2):
            read(chains, problem, np.repeat(problem["noise"], 3 * len(traits)))
        return chains

    assert_same(run([0]), run([0, 1]), those=slice(0, 3))


def test_fits_that_share_a_read_are_drawn_as_one_set_and_have_the_bits_that_each_has_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Also where they don't move the same pieces, and where one has read by itself in between."""
    monkeypatch.setattr(piece_sweeps, "PIECE", 50)
    problem, counts, drawn, launched = made(14, samples=2_500), [3, 4, 2], list[int](), piece_chains.launch
    pieces = Pieces(problem["member_blocks"])
    numbers = list(range(len(pieces.bounds) - 1))
    moving = [[None, None, numbers[::2]], [numbers[1:], None, None], [None, None, None]]

    def launch(kernel, first, *arguments):
        if kernel is piece_chains.draw:
            drawn.append(np.count_nonzero(first >= 0))  # the chains
        return launched(kernel, first, *arguments)

    def begun(trait: int, source: Source, passes: int = 2) -> PieceChains:
        return chains_over(problem, {trait: (model_of(problem, trait), counts[trait])}, source=source, sets=range(counts[trait]), passes=passes, seed=3)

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
    noise = np.repeat(problem["noise"], 3)

    def begun(trait: int, source: Source) -> PieceChains:
        return chains_over(problem, {trait: (adjusting(problem, adjusted[trait]), 3)}, source=source, sets=range(3), passes=2, seed=9)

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


def test_a_read_begins_with_one_pass_of_its_own_wherever_its_pieces_are(monkeypatch: pytest.MonkeyPatch) -> None:
    """The products of the next piece come with the steps of the one before, also from another block, once a read has come by it. Where each block has codes of its own, each begins with a pass, and the
    chains have the same bits."""
    monkeypatch.setattr(piece_sweeps, "PIECE", 3)
    problem, alone, handing, found = linked_problem(3), list[int](), piece_chains.handed_over, list[PieceChains]()

    def handed_over(leaving, *arguments):
        alone[-1] += leaving is None
        return handing(leaving, *arguments)

    monkeypatch.setattr(piece_chains, "handed_over", handed_over)
    for tiles, expected in ((problem["tiles"], [2, 1, 1, 1]), (problem["apart"], [2, 2, 2, 1])):
        found.append(chains_over(problem, {0: (model_of(problem), 4)}, sets=[0, 0, 1, 1], passes=2, seed=5))
        alone.clear()
        for moving in (None, None, [0, 2], [2]):
            alone.append(0)
            read(found[-1], problem | {"tiles": tiles}, np.repeat(problem["noise"], 4), moving)
        assert alone == expected
    assert_same(*found)


@pytest.mark.parametrize("piece", range(6))
def test_a_shared_read_that_breaks_off_is_done_again_from_where_it_was(monkeypatch: pytest.MonkeyPatch, piece: int) -> None:
    """Two fits have no memory left in the middle of moving a piece. Each then reads by itself, and has the bits of a fit whose reads all went well."""
    monkeypatch.setattr(piece_sweeps, "PIECE", 3)
    problem, moved, handing = linked_problem(3), list[int](), piece_chains.handed_over
    noise = np.repeat(problem["noise"], 4)

    def handed_over(leaving, steps, *arguments):
        if leaving is not None:
            moved.append(steps.shape[1])
            if len(moved) == piece + 1:
                raise MemoryError
        return handing(leaving, steps, *arguments)

    def reading(source: Source, trait: int) -> PieceChains:
        chains = chains_over(problem, {trait: (model_of(problem), 4)}, source=source, sets=[0, 0, 1, 1], passes=2, seed=5)
        for _turn in range(3):
            chains.read(noise)
        return chains

    whole, found = [reading(Tiled(problem), trait) for trait in range(2)], dict[int, PieceChains]()
    monkeypatch.setattr(piece_chains, "handed_over", handed_over)
    side_by_side(Tiled(problem), range(2), 2, lambda trait, seat: found.update({trait: reading(seat, trait)}))
    assert moved == [8] * (piece + 1) + [4] * 2 * (3 - piece % 3) + [8] * 3 * (2 - piece // 3)
    for trait, chains in enumerate(whole):
        assert_same(found[trait], chains)
        np.testing.assert_array_equal(found[trait].visits, chains.visits)
        assert_residuals(problem, np.zeros(4, dtype=np.int64), chains, chains.residuals())


def test_a_chance_to_act_is_a_weight_of_the_nodes_that_do() -> None:
    """The same law with a class for every member, whose nodes have the chance in their weights."""
    problem, chance, acts = linked_problem(3), np.linspace(0.05, 0.9, 8), np.array([False, True, True])
    model, options = model_of(problem), {"sets": range(3), "passes": 3, "seed": 7}
    own = problem["log_density"][0, problem["classes"]] + np.where(acts, np.log(chance)[:, None], np.log1p(-chance)[:, None])
    laws = model.law._replace(acting=chance, acts=acts), model.law._replace(log_density=own, grid=problem["grid"][0, problem["classes"]], classes=np.arange(8, dtype=np.uint8))
    chains, other = (chains_over(problem, {0: (model._replace(law=law), 3)}, **options) for law in laws)
    for _turn in range(5):
        for each in (chains, other):
            read(each, problem, np.repeat(problem["noise"], 3))
    np.testing.assert_allclose(chains.effect, other.effect, rtol=1e-4)


def test_the_second_chain_of_a_pair_is_the_first_one_with_the_normal_numbers_turned_round() -> None:
    """The first has the bits that it has without a partner. Where nothing is measured the second is its exact negative, trades between linked records included."""
    problem, noise = linked_problem(5), np.full(8, 0.9)
    empty = problem | {"residuals": np.zeros_like(problem["residuals"])}
    for given in (problem, empty):
        paired, single = (chains_over(given, {0: (model_of(given), 8)}, sets=np.arange(8) // 2, passes=3, seed=4, paired=own) for own in (True, False))
        for _turn in range(3):
            read(paired, given, noise)
            read(single, given, noise)
        np.testing.assert_array_equal(paired.effect[::2], single.effect[::2])
        np.testing.assert_array_equal(paired.residuals()[::2], single.residuals()[::2])
        assert np.all(np.any(paired.effect[1::2] != single.effect[1::2], axis=1))
    assert np.all(np.any(paired.effect != 0.0, axis=1))
    np.testing.assert_array_equal(paired.effect[1::2], -paired.effect[::2])


def test_a_pair_stays_together() -> None:
    """In one set of sums, or the halves would say too little of an average's error. And a yes/no trait's chains come without pairs."""
    problem = linked_problem(5)
    model = model_of(problem)
    for count, sets in ((4, [0, 0, 0, 1]), (3, [0, 0, 1])):
        with pytest.raises(ValueError, match="a pair is two chains"):
            chains_over(problem, {0: (model, count)}, sets=sets, passes=1, seed=1, paired=True)
    with pytest.raises(ValueError, match="without pairs"):
        chains_over(problem, {0: (model._replace(reference=SimpleNamespace()), 4)}, sets=[0, 0, 1, 1], passes=1, seed=1, paired=True)
    paired, single = (chains_over(problem, {0: (model, 4)}, sets=[0, 0, 1, 1], passes=1, seed=1, paired=own) for own in (True, False))
    with pytest.raises(ValueError, match="go on from single ones"):
        paired.go_on(**single.held())


def test_chains_go_on_elsewhere_to_the_bit() -> None:
    """Also after all effects have changed their size, which is then in the law as well as in the chains."""
    problem = made(16)
    noise, factors = np.full(3, problem["noise"][2]), np.full(3, 1.25)
    here, there, plain = (chains_over(problem, {2: (model_of(problem, 2), 3)}, sets=range(3), passes=2, seed=6) for _place in range(3))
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


def long_problem(seed: int, samples: int = 300, members: int = 1_500, lacking: float = 0.0) -> dict:
    """One block of more records than a piece has, under a normal law. The two on either side of the first piece's end are nearly the same, and one of them acts. A share of
    the people, ``lacking``, don't have the trait."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(-60, 61, (members, samples)).astype(np.int8)
    codes[PIECE] = np.where(rng.random(samples) < 0.97, codes[PIECE - 1], codes[PIECE])
    middle, scale, covariates = codes.mean(axis=1), codes.std(axis=1), np.ones((samples, 1))
    design = (codes.T - middle) / scale
    outcome = 0.5 * design[:, PIECE - 1] + rng.standard_normal(samples)
    counted = (rng.random(samples) >= lacking).astype(np.float64)
    design, outcome = ((values - counted @ values / counted.sum()) * counted.reshape(-1, *[1] * (values.ndim - 1)) for values in (design, outcome))
    (own, _coefficients), = shared_covariates(covariates, np.ones((1, 1), dtype=bool), counted[:, None] > 0.0)
    return dict(
        tiles=[CodeBlockTile(codes, middle, scale, np, 1 << 26)], bounds=[(0, members)], member_blocks=[np.arange(members)], group=np.arange(members), sign=np.ones(members),
        classes=np.zeros(members, dtype=np.int64), covariates=covariates, masks=counted[None], factors=[covariate_whitener(np, covariates * counted[:, None])], projected=[design], adjusted=own,
        residuals=outcome[None], grid=np.full((1, 1, 1), np.log(0.5 / members)), log_density=np.zeros((1, 1, 1)), log_scale=np.zeros((members, 1)),
        squares=np.sum(design**2, axis=0)[:, None], noise=np.array([1.0]),
    )


@pytest.mark.parametrize("lacking", [0.0, 0.4])
def test_reads_that_take_turns_between_layouts_have_the_posterior_s_means(lacking: float) -> None:
    """Each record's rows, sign and table are those of its piece, wherever that ends, also among a trait's own people: the residuals say so to the digits of single precision."""
    problem, count, passes = long_problem(21, lacking=lacking), 16, 5
    noise, chains = np.ones(count), chains_over(problem, {0: (adjusting(problem, problem["adjusted"]), count)}, sets=range(count), passes=passes, seed=5, layouts=2)
    assert [own.pieces.bounds.tolist() for own in chains._layouts] == [[0, PIECE, 1_500], [0, PIECE // 2, 1_500]]
    for turn in range(50):
        if turn == 10:
            chains.restart()
        read(chains, problem, noise)
    assert chains.visits.tolist() == [40 * passes] * 1_500
    design, outcome = problem["projected"][0], problem["residuals"][0]
    np.testing.assert_allclose(chains.residuals(), outcome - chains.effect @ design.T, atol=1e-4)
    wanted = design.T @ np.linalg.solve(design @ design.T + 1_500 / 0.5 * np.eye(outcome.size), outcome)
    found = chains.averages()[:, SUMS.index("mean")]
    apart = (found.mean(axis=0) - wanted) / (found.std(axis=0, ddof=1) / np.sqrt(count))
    # A share of t with 15 degrees of freedom, whose variance is 15 / 13.
    assert 0.8 < np.mean(apart**2) < 1.6 and np.max(np.abs(apart)) < 8.0, (np.mean(apart**2), np.max(np.abs(apart)))


def many_blocks(seed: int) -> list[dict]:
    """290 members in two blocks of the genotypes. Each of 250 records is linked to those before it, six are near copies of one 40 places back, and 40 members are copies of a record, next to it or 40 places on, with either
    sign: so partners lie in different blocks of ``visits.BLOCK``, pieces and blocks. Each of two traits is measured in about 60 % of the people, mostly those on one side of a covariate that the records
    follow. The law is normal, so each has a posterior in closed form: its ``mean``, its ``covariance``, and what the effects are ``turned`` by to have variances of 1 without covariance, the narrowest direction first."""
    rng, people, ends = np.random.default_rng(seed), 600, (0, 120, 250)
    side, latent, group = np.where(rng.random(people) < 0.5, -1, 1), rng.standard_normal((ends[-1], people)), []
    for record in range(1, ends[-1]):
        latent[record] = 0.85 * latent[record - 1] + np.sqrt(1.0 - 0.85**2) * latent[record]
    codes = np.clip(np.rint(35.0 * latent + 20.0 * side), -127, 127).astype(np.int8)
    for first, way in ((5, 1), (30, -1), (75, 1), (125, -1), (160, 1), (205, -1)):
        codes[first + 40] = np.where(rng.random(people) < 0.97, way * codes[first], codes[first + 40])
    for start, stop in zip(ends, ends[1:]):
        own = list(range(start, stop))
        for number, record in enumerate((start + rng.choice(75, 20, replace=False)).tolist()):
            own.insert(own.index(record) + (40 if number % 3 == 0 else 1), record)
        group.append(own)
    member_blocks, group = [np.arange(140), np.arange(140, 290)], np.concatenate(group)
    sign, log_scale, middle, scale = np.where(rng.random(290) < 0.5, -1.0, 1.0), rng.normal(0.0, 0.7, 290), codes.mean(axis=1), codes.std(axis=1)
    records, covariates = ((codes.T - middle) / scale)[:, group] * sign, np.column_stack([np.ones(people), side + rng.normal(0.0, 0.3, people), rng.standard_normal(people)])
    training, together, problems = np.column_stack([rng.random(people) < np.where(way * side > 0, 0.8, 0.4) for way in (1, -1)]), SharedCodes.of(codes), []
    for (own, _coefficients), counted in zip(shared_covariates(covariates, np.ones((2, 3), dtype=bool), training), training.T.astype(np.float64), strict=True):
        outcome = records @ (rng.standard_normal(290) * np.sqrt(0.02) * (rng.random(290) < 0.2)) + 0.5 * side + rng.standard_normal(people)
        basis = own.own @ covariate_whitener(np, own.own)
        design, residual = (values - basis @ (basis.T @ values) for values in ((records.T * counted).T, outcome * counted))
        covariance = np.linalg.inv(design.T @ design + np.diag(np.exp(-log_scale) / 0.02))
        variances, axes = np.linalg.eigh(covariance)
        problems.append(dict(
            tiles=[CodeBlockTile.from_rows(together, np.arange(*own), middle[slice(*own)], scale[slice(*own)]) for own in zip(ends, ends[1:])], bounds=list(zip(ends, ends[1:])), member_blocks=member_blocks,
            group=group, sign=sign, classes=np.zeros(290, dtype=np.int64), covariates=covariates, masks=counted[None], projected=[design], residuals=residual[None], adjusted=own,
            grid=np.full((1, 1, 1), np.log(0.02)), log_density=np.zeros((1, 1, 1)), log_scale=log_scale[:, None], squares=np.sum(design**2, axis=0)[:, None], mean=covariance @ (design.T @ residual),
            covariance=covariance, turned=axes / np.sqrt(variances),
        ))
    return problems


def test_records_linked_across_many_blocks_have_the_posterior_s_covariance(monkeypatch: pytest.MonkeyPatch) -> None:
    """A piece is drawn block by block, and a trade between two of its blocks has to count steps that neither has been told of yet. If it doesn't, the narrow directions of the posterior come out about half as wide again."""
    for module in (piece_sweeps, piece_chains):
        monkeypatch.setattr(module, "PIECE", 100)
    problems, count, first, reads = many_blocks(1), 16, 60, 360
    models = {trait: (adjusting(problem, problem["adjusted"]), count) for trait, problem in enumerate(problems)}
    chains = chains_over(problems[0], models, sets=np.arange(2 * count) // 2, passes=4, seed=7, layouts=2, paired=True)
    assert [own.pieces.bounds.tolist() for own in chains._layouts] == [[0, 100, 140, 240, 290], [0, 50, 140, 190, 290]]
    wide = np.zeros((2, 290))
    for turn in range(first + reads):
        if turn == first:
            chains.restart()
        read(chains, problems[0], np.ones(2 * count))
        if turn >= first:
            for own, states, problem in zip(wide, np.split(chains.states(), 2), problems):
                own += np.mean(((states - problem["mean"]) @ problem["turned"]) ** 2, axis=0) / reads
    for own, means, problem in zip(wide, np.split(chains.averages()[:, SUMS.index("mean")], 2), problems):
        quarters = [part.mean() for part in np.array_split(own, 4)]
        assert np.max(np.abs(np.array(quarters) - 1.0)) < 0.04, quarters
        away = np.abs(means.mean(axis=0) - problem["mean"]) / np.sqrt(np.diagonal(problem["covariance"]))
        assert np.max(away) < 0.15, np.max(away)


def test_chains_go_on_elsewhere_in_the_layout_whose_turn_it_is() -> None:
    problem = long_problem(22)
    noise = np.ones(3)
    plain, here, there = (chains_over(problem, {0: (model_of(problem), 3)}, sets=range(3), passes=2, seed=6, layouts=layouts) for layouts in (1, 2, 2))
    for chains in (plain, here):
        read(chains, problem, noise)
    assert_same(plain, here)
    there.go_on(**here.held())
    for chains in (plain, here, there):
        read(chains, problem, noise)
    assert_same(here, there)
    assert not np.array_equal(plain.effect, here.effect)
    # A read of some pieces means the first layout's, whichever read it is.
    read(here, problem, noise)
    before = here.effect.copy()
    read(here, problem, noise, [1])
    np.testing.assert_array_equal(here.effect[:, :PIECE], before[:, :PIECE])
    assert np.all(here.effect[:, PIECE:] != before[:, PIECE:])


def test_a_read_by_the_tables_of_another_layout_stops_before_it_lays_them_out() -> None:
    problem = long_problem(24)
    chains = chains_over(problem, {0: (model_of(problem), 2)}, sets=range(2), passes=1, seed=8, layouts=2)
    read(chains, problem, np.ones(2))
    first, second = chains._layouts
    second.by_trait[:] = first.by_trait
    with pytest.raises(RuntimeError, match="those of other pieces"):
        read(chains, problem, np.ones(2))


def test_a_layout_is_made_once_and_only_where_a_block_is_longer_than_a_piece() -> None:
    problem, source, options = long_problem(23), Source(), {"sets": range(2), "passes": 1, "seed": 7}
    one, two = (chains_over(problem, {0: (model_of(problem), 2)}, source, layouts=layouts, **options) for layouts in (1, 2))
    for chains in (one, two):
        read(chains, problem, np.ones(2))
    first, second = two._layouts
    assert first.by_trait == one.weighed and second.by_trait == [None] and [own.pieces.bounds[1] for own in (first, second)] == [PIECE, PIECE // 2]
    read(two, problem, np.ones(2))
    made_there, = second.by_trait
    for _read in range(2):
        read(two, problem, np.ones(2))
    assert two._by_trait == [made_there] and len(made_there.links) == 2 and first.by_trait == one.weighed
    short = made(16)
    chains = chains_over(short, {2: (model_of(short, 2), 2)}, layouts=2, **options)
    assert len(chains._layouts) == 1 and chains._pieces.origin is None
    with pytest.raises(ValueError, match="neighbours in their own order"):
        Pieces([np.arange(1_500)[::-1]]).moved(PIECE // 2)


def test_exponentials_are_right_to_the_last_digits_of_single_precision() -> None:
    values = np.concatenate([-np.geomspace(1e-30, 87.0, 5_001), [0.0, -5_000.0, -np.inf]]).astype(np.float32)
    found = np.array([exponentials.exponential(value) for value in values])
    np.testing.assert_allclose(found[:-2], np.exp(values[:-2].astype(np.float64)), rtol=3.0 * np.finfo(np.float32).eps)
    assert np.all((0.0 <= found[-2:]) & (found[-2:] < 1e-37))


@compiled(nogil=True)
def _by_eight(heights, found):
    for at in range(0, heights.shape[0], lanes.LANES):
        lanes.write(found, at, visits._weight(lanes.read(heights, at)))


def test_a_weight_is_the_exponential_and_nothing_where_that_is_faint() -> None:
    heights = np.concatenate([-np.geomspace(1e-30, 79.9, 4_995), [0.0, -80.0, -5_000.0, -np.inf, -3e38]]).astype(np.float32)
    found = np.empty_like(heights)
    _by_eight(heights, found)
    counts = heights > visits._FAINT
    np.testing.assert_allclose(found[counts], np.exp(heights[counts].astype(np.float64)), rtol=3.0 * np.finfo(np.float32).eps)
    assert not found[~counts].any()


def test_a_pass_s_random_numbers_follow_their_laws_and_tell_nothing_of_each_other() -> None:
    state, lots = np.empty(lanes.STATE, dtype=np.uint32), np.empty((len(visits.LOTS), 2**17), dtype=np.float32)
    lanes.begin(5 + (np.arange(lanes.LANES) << visits.KEY), state)
    visits._draw_lots(state, np.float32(1.0), lots)
    # A right law is refused once in 10,000 times (Kolmogorov and Smirnov).
    for name, numbers in zip(visits.LOTS, lots.astype(np.float64)):
        assert stats.kstest(numbers, {"normal": "norm", "wait": "expon"}.get(name, "uniform")).pvalue > 1e-4, name
    whole = np.concatenate([lots, np.roll(lots, 1, axis=1), np.roll(lots, lanes.LANES, axis=1), np.square(lots[2:3])]).astype(np.float64)
    # Five standard errors of a correlation of 0: once in two million times for each of the pairs.
    assert np.abs(np.corrcoef(whole) - np.eye(len(whole))).max() < 5.0 / np.sqrt(lots.shape[1])


def _terms(density: np.ndarray, grid: np.ndarray, middle: float) -> tuple[np.ndarray, np.ndarray]:
    """A member's terms under a law of these log densities and log variances, the latter raised by ``middle`` in units of its likelihood, and its least loss."""
    nodes = -(-len(grid) // lanes.LANES) * lanes.LANES
    laws = np.full((2, 1, nodes), -np.inf, dtype=np.float32)
    laws[0, 0, : len(grid)], laws[1] = density, 0.0
    laws[1, 0, : len(grid)] = grid
    terms, least = np.empty((1, len(visits._TERMS), nodes), dtype=np.float32), np.empty(1, dtype=np.float32)
    ones = np.ones(nodes, dtype=np.float32)
    visits._lay_out(np.array([middle], dtype=np.float32), np.zeros(1, dtype=np.uint8), laws[0], laws[1], ones, np.zeros((2, 1)), terms, least)
    return terms, least


def _visited(terms: np.ndarray, pull: float, of_lane: np.ndarray, of_node: np.ndarray) -> SimpleNamespace:
    """As many visits as ``of_lane`` has numbers, each to a member of its own with these ``terms`` and this ``pull`` that is linked to none, and what they find."""
    members, nodes = len(of_lane), terms.shape[2]
    single, laid = np.float32, np.repeat(terms, members, axis=0)
    found = SimpleNamespace(
        effect=np.zeros(members, dtype=single), node=np.zeros(members, dtype=np.int64), tally=np.zeros((members, len(SUMS)), dtype=single), seen=np.zeros((members, 2, nodes), dtype=single), sizes=[],
    )
    start, nothing, lots = np.full(members, pull, dtype=single), np.zeros(members, dtype=single), np.zeros((len(visits.LOTS), members), dtype=single)
    lots[0], lots[1] = of_lane, of_node
    for first in range(0, members, visits.BLOCK):
        here = min(visits.BLOCK, members - first)
        visits._visit(
            first, np.zeros((here, visits.BLOCK), dtype=single), laid, start, nothing, np.ones(members, dtype=single), lots, True, found.effect, found.node, nothing,
            np.zeros((members, 0), dtype=single), np.zeros(0, dtype=single), np.empty(nodes, dtype=single), np.empty(nodes, dtype=single), np.zeros(visits.BLOCK, dtype=single), np.empty(here, dtype=single),
            found.tally, found.seen,
        )
    return found


@pytest.mark.parametrize("omega", [1e-9, 1.0, 1e5])
@pytest.mark.parametrize("pull", [0.0, 1.0, -30.0, 300.0])
@pytest.mark.parametrize("log_scale", [-9.0, 0.0, 9.0])
def test_a_law_in_single_precision_is_the_law(omega: float, pull: float, log_scale: float) -> None:
    grid, density = np.linspace(-24.0, 2.0, 67), np.log(np.random.default_rng(6).dirichlet(np.ones(67)))
    h, prior = pull * np.sqrt(omega), np.exp(log_scale + grid)
    # An effect of a normal prior's variance, seen with the precision omega and the pull h: each node's own normal law, and how likely the node is.
    own = prior / (1.0 + omega * prior)
    height = density - 0.5 * np.log1p(omega * prior) + 0.5 * h * h * own
    chance = np.exp(height - height.max())
    chance /= chance.sum()
    mean = h * (chance @ own)
    variance = chance @ (own + np.square(h * own - mean))
    terms, _least = _terms(density, grid, log_scale + np.log(omega))
    one = np.full(1, 0.5, dtype=np.float32)
    found = _visited(terms, pull, one, one)
    # A digit of half the squared pull is one of the exponent.
    within = 1e-5 + 1e-7 * pull * pull
    np.testing.assert_allclose(found.seen[0, 0, :67], chance, atol=within)
    np.testing.assert_allclose(found.seen[0, 1, :67], pull * pull * chance, atol=within * pull * pull)
    assert not found.seen[0, :, 67:].any()
    of_mean, of_square, of_variance, shift = found.tally[0].astype(np.float64)
    assert abs(of_mean / np.sqrt(omega) - mean) <= within * (abs(mean) + np.sqrt(variance))
    assert of_square == pytest.approx(of_mean**2, rel=1e-6) and shift == pytest.approx(pull)
    assert abs(of_variance / omega - variance) <= within * variance


@pytest.mark.parametrize("product", [0.0, 1e-3, -1e6])
def test_a_record_that_a_trait_s_people_lack_keeps_its_law(product: float) -> None:
    """Its x'x is 0 and its x'r what rounding leaves, which can be anything beside that. The variance and the slopes are those of the law alone: the slopes the mean of its rates."""
    grid, density, rates, passes = np.linspace(-24.0, 2.0, 64), np.random.default_rng(7).dirichlet(np.ones(64)), np.linspace(-1.0, 3.0, 64), 4
    law = Law(np.log(density)[None], grid[None], np.zeros(1), rates=rates[None], stretches=np.ones((1, 64)))
    laws, one, none = Laws(*visits.laid([law], 1), *(values[None] for values in law.at(np.arange(1)))), np.ones(1), np.zeros(1, dtype=np.int64)
    effect, sums = np.zeros(1, dtype=np.float32), np.empty((len(SUMS) + 1, 1))
    visits._passes(
        np.zeros((1, 1), dtype=np.int16), np.zeros((1, 0), dtype=np.float32), 0, none[:0], np.zeros((1, 1), dtype=np.uint64), laws, 0, 0.0,
        np.zeros(1), 1.0, one, none, one, np.full((1, 1), product, dtype=np.float32), 0, 1, passes, 5, np.float32(1.0), effect, sums,
    )
    np.testing.assert_allclose(sums[SUMS.index("variance"), 0] / passes, density @ np.exp(grid), rtol=1e-5)
    np.testing.assert_allclose(sums[-1, 0] / passes, density @ rates, rtol=1e-5, atol=1e-5)
    assert sums[SUMS.index("mean"), 0] == 0.0 and np.isfinite(effect[0])


@pytest.mark.parametrize("members", [5, 32, 70])
def test_a_member_has_the_correlations_of_its_own_block_beside_the_covariates(members: int) -> None:
    rng, block = np.random.default_rng(9), (np.arange(members) - members) // visits.BLOCK
    table, load = rng.integers(-32767, 32768, (members, members)).astype(np.int16), 0.2 * rng.standard_normal((members, 3 * lanes.LANES)).astype(np.float32)
    # The last eight directions are another trait's.
    of_trait = 2 * lanes.LANES
    beside, close = table * piece_sweeps._UNIT - load[:, :of_trait].astype(np.float64) @ load[:, :of_trait].T, visits._close(table, load, of_trait)
    for j in range(members):
        own = np.flatnonzero(block == block[j])
        np.testing.assert_allclose(close[j, : own.size], beside[j, own], atol=1e-6)
        assert not close[j, own.size :].any()


@compiled(error_model="numpy")
def _passed_on(table: np.ndarray, taken: np.ndarray, moved: np.ndarray, seen: np.ndarray, whole: np.ndarray) -> None:
    """``moved`` after passes in which the members take the steps ``taken`` [passes, members] block by block, what each had been told of when its turn came, ``seen`` [passes, members], and at the end of each pass, ``whole``."""
    members, blocks, sums, now = moved.shape[0], -(-moved.shape[0] // visits.BLOCK), np.empty((visits.BLOCK, lanes.LANES), dtype=np.float32), np.empty(visits.BLOCK, dtype=np.int16)
    steps, left, units = np.zeros(members, dtype=np.int16), np.zeros(members, dtype=np.float32), np.zeros(blocks, dtype=np.float32)
    for turn in range(taken.shape[0]):
        for block in range(blocks):
            first, end = visits._border(members, block), visits._border(members, block + 1)
            visits._tell(table, first, end, steps, units, sums, moved)
            seen[turn, first:end] = moved[first:end]
            units[block] = visits._in_whole_numbers(taken[turn, first:end], left[first:end], now)
            visits._move_on(table, first, end, now, units[block], moved)
            steps[first:end] = now[: end - first]
        for j in range(members):
            whole[turn, j] = moved[j] + visits._behind(table, j, visits._end_of_block(members, j), steps, units)


@pytest.mark.parametrize("members", [1, 7, 31, 32, 33, 64, 65, 96, 200])
def test_each_block_is_told_of_every_step_before_its_turn(members: int) -> None:
    """From half of the table: the steps of the earlier blocks in the same pass and of all others in the last one. After a pass every member has the whole sum, the others' last steps added. The steps are told in units of
    1/8192 of a block's largest, and what is still to be told of a member stays below half a unit whatever the number of passes."""
    rng, passes = np.random.default_rng(members), 20
    table = np.tril(rng.integers(-30_000, 30_000, (members, members), dtype=np.int16))
    table += np.tril(table, -1).T
    taken = rng.standard_normal((passes, members)).astype(np.float32)
    seen, whole, block = np.empty((passes, members), dtype=np.float32), np.empty((passes, members), dtype=np.float32), (np.arange(members) - members) // visits.BLOCK
    _passed_on(table, taken, np.zeros(members, dtype=np.float32), seen, whole)
    for turn in range(passes):
        before = taken[:turn].sum(axis=0) + np.where(block < block[:, None], taken[turn], 0.0)
        # Of each member less than half a unit of some pass is left, and a sum of so many products of single precision is rounded to about 1e-7 of their size.
        within = np.abs(table.astype(np.float64)).sum(axis=1).max() * (0.51 * np.abs(taken).max() / visits._MOST + 1e-6 * passes)
        np.testing.assert_allclose(seen[turn], np.sum(table * before, axis=1), atol=within)
        np.testing.assert_allclose(whole[turn], table.astype(np.float64) @ taken[: turn + 1].sum(axis=0), atol=within)


def _weighing(weights: np.ndarray) -> np.ndarray:
    """The terms of a member whose nodes have these ``weights`` whatever its pull."""
    with np.errstate(divide="ignore"):
        return np.stack([np.log(weights), np.zeros(len(weights)), np.ones(len(weights))])[None].astype(np.float32)


def test_nodes_are_drawn_as_often_as_their_weights_say() -> None:
    weights = np.array([0.1, 0.0, 0.3, 0.05, 0.0, 0.02, 0.03, 0.1, 0.2, 0.05, 0.15, 0.0, 0.0, 0.0, 0.0, 0.0])
    fine, terms, by_lane = ((np.arange(20_000) + 0.5) / 20_000).astype(np.float32), _weighing(weights), weights.reshape(-1, lanes.LANES)
    of_lanes = _visited(terms, 0.0, fine, np.zeros_like(fine)).node % lanes.LANES
    np.testing.assert_allclose(np.bincount(of_lanes, minlength=lanes.LANES) / len(fine), by_lane.sum(axis=0), atol=2e-4)
    for lane in np.unique(of_lanes):
        nodes = _visited(terms, 0.0, np.full_like(fine, fine[of_lanes == lane][0]), fine).node
        assert np.all(nodes % lanes.LANES == lane)
        np.testing.assert_allclose(np.bincount(nodes // lanes.LANES, minlength=2) / len(fine), by_lane[:, lane] / by_lane[:, lane].sum(), atol=2e-4)


def test_no_node_without_a_weight_is_drawn_from_what_rounding_leaves_over() -> None:
    """The sum up to a lane in single precision can be above that up to the next, and a random number between the two: a lane without a weight must not come of it."""
    rng, most = np.random.default_rng(6), np.float32(1.0 - 2.0**-24)
    for _law in range(300):
        weights = np.where(rng.random(40) < 0.6, 0.0, np.exp(rng.normal(0.0, 6.0, 40)))
        weights[rng.integers(40)] = 1.0
        lots = []
        for sums in (np.cumsum(weights.reshape(-1, lanes.LANES).sum(axis=0)), *np.cumsum(weights.reshape(-1, lanes.LANES), axis=0).T):
            borders = (sums / max(sums[-1], 1e-300)).astype(np.float32)
            lots.append(np.concatenate([[0.0, most], *(np.clip(np.nextafter(borders, way), 0.0, most) for way in np.float32([0.0, 1.0])), np.clip(borders, 0.0, most)]).astype(np.float32))
        of_lane, of_node = (each.ravel() for each in np.meshgrid(lots[0], np.unique(np.concatenate(lots[1:]))))
        assert np.all(weights[_visited(_weighing(weights / weights.max()), 0.0, of_lane, of_node).node] > 0.0)


@pytest.mark.parametrize("moving", [None, [1]])
def test_chains_go_on_within_a_read_after_any_of_its_blocks(moving: list[int] | None) -> None:
    """Others take on what they hold after a block: the rest of that read and the next ones are the same to the bit."""
    problem, count = linked_problem(3), 4
    noise, blocks = np.repeat(problem["noise"], count), list(zip(problem["bounds"], problem["tiles"], strict=True))

    def chains() -> PieceChains:
        return chains_over(problem, {0: (model_of(problem), count)}, sets=[0, 0, 1, 1], passes=3, seed=5)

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
        work = piece_chains.one_read(stopped._source, [(stopped, noise, moving, None)])
        for (start, end), tile in blocks[: stop + 1]:
            work.block(start, end, tile, {}, {})
        other.go_on(**deepcopy(stopped.held()))
        found = after(other)
        assert found.keys() == expected.keys() and "midway" not in found
        for name, values in expected.items():
            np.testing.assert_array_equal(found[name], values)
