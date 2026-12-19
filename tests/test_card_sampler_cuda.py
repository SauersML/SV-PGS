"""The card's draws come from the posterior: against its closed form where all effects are normal, and against all combinations of nodes for a few linked records."""
from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from sv_pgs import card_sampler, yes_no_terms
from sv_pgs.card_genotypes import Covariates, People
from sv_pgs.card_sampler import CardSampler, Layout, Likelihoods, Own, Prior, laid_out_bytes, sampler_bytes, squares
from sv_pgs.card_shares import CHUNK, Share, Shares, alone
from sv_pgs.card_tables import WORD, Tables
from sv_pgs.code_products import CodeBlockTile
from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.covariates import Adjusted
from sv_pgs.memory_broker import HOST, MemoryBroker, current_broker, device_pool, memory_scope
from sv_pgs.piece_chains import Model
from sv_pgs.piece_sweeps import Pieces
from sv_pgs.visits import LINKED, SUMS, Law
from sv_pgs.yes_no_chains import YesNoChains
from sv_pgs.yes_no_terms import CURVE, Asked, about, in_units, terms_of
from tests.budgets import detected_cards
from tests.halves import in_halves, weighing
from tests.packed import packed_genotypes
from tests.test_piece_chains import read
from tests.test_piece_sweeps import Source

cupy = _try_import_cupy()
pytestmark = pytest.mark.cuda

PEOPLE, PADDED, TRAITS, PASSES = 3_900, 4_096, 2, 2
MANY = 2 * CHUNK + 3_900
NOISE, SIZE = np.array([1.0, 1.3]), 0.7


def _problem(members: int, seed: int, people: int = PEOPLE, dosages: bool = True):
    """Records in runs of eight that share nineteen twentieths of their alleles with the one before; every third counts the
    other allele, every fifth has codes between whole genotypes. In every other run the alleles are commoner among people of one ancestry, which a covariate follows, so
    these records are correlated everywhere until the covariates are out. The last record has twelve carriers, none of whom counts for the second trait. The first trait is measured, the second has people of unequal weight that follow the same
    covariate. The last two members are a copy of the second record and a negated one of another, in pieces of 256 one that a border parts from its record. Codes, the
    members' ``group`` and ``sign``, means, scales, covariates [.][person], weights, residuals, and for each trait its own rows [member][person] in the metric of its
    weights, free of the covariates."""
    rng, records = np.random.default_rng(seed), members - 2
    group, sign = np.append(np.arange(records), [1, 254 if records > 254 else records // 2]), np.append(np.ones(members - 1), -1.0)
    ancestry = rng.random(people) < 0.4
    alleles, of_allele = np.zeros((records, 2 * people), dtype=np.int8), np.repeat(ancestry, 2)
    for record in range(records):
        fresh = rng.random(2 * people) < rng.uniform(0.1, 0.5) + (0.35 * of_allele if record // 8 % 2 == 0 else 0.0)
        alleles[record] = fresh if record % 8 == 0 else np.where(rng.random(2 * people) < 0.95, alleles[record - 1], fresh)
    carriers = rng.choice(people, 12, replace=False)
    alleles[-1], alleles[-1, 2 * carriers] = 0, 1
    codes = 127 * (alleles[:, ::2] + alleles[:, 1::2] - 1)
    if dosages:
        codes[::5] = np.clip(codes[::5] + rng.integers(-20, 21, codes[::5].shape), -127, 127)
    codes[1::3] *= -1
    codes = codes.astype(np.int8)
    covariates = np.stack([np.ones(people), ancestry + 0.2 * rng.standard_normal(people), rng.standard_normal(people)])
    weights = np.stack([np.ones(people), in_halves(0.25 / np.cosh(0.6 * covariates[1]) ** 2)])
    weights[1, carriers] = 0.0
    means, scales = codes.mean(axis=1), codes.std(axis=1)
    design, rows, residuals = (sign[:, None] * ((codes - means[:, None]) / scales[:, None])[group]), [], []
    for weight in weights:
        root = np.sqrt(weight)
        basis = np.linalg.qr((covariates * root).T)[0]
        own = design * root
        rows.append(own - (own @ basis) @ basis.T)
        effects = np.where(rng.random(members) < min(1.0, 8.0 / members), rng.normal(0.0, 5.0 / np.sqrt(people), members), 0.0)
        residual = effects @ rows[-1] + rng.standard_normal(people) * (weight > 0.0)
        residuals.append(residual - basis @ (basis.T @ residual))
    return codes, group, sign, means, scales, covariates, weights, np.stack(residuals), rows


def _chains(problem, density: np.ndarray, grid: np.ndarray, log_scale: np.ndarray, chains: int, shared: int = 1, beside: int = 1, before: int = 0, share: Share | None = None, **more: np.ndarray):
    """``chains`` of each trait, ``shared`` of them to a set of sums, and the residuals without any effect. ``density`` [class][node], ``log_scale`` [record], the
    classes in turn; a part of every variance is the chains' own size. ``more``: what else a ``Prior`` has, without the axis of the traits. With a ``share`` they are one card's."""
    codes, group, sign, means, scales, covariates, weights, residuals, rows = problem
    share = share or alone(codes.shape[1])
    records, owner = group.size, np.repeat(np.arange(TRAITS), chains)
    packed, adjusting, targets = packed_genotypes(cupy, codes, people=share.people), Covariates(cupy, share.placed(cupy, covariates)), share.placed(cupy, np.sqrt(weights) * residuals)
    layout = Layout(cupy, len(share.people), packed, means, scales, group, sign, adjusting, owner.size, beside, share)
    state = People(cupy, [adjusting] * TRAITS, share.placed(cupy, weights), targets[owner], owner, share)
    prior = Prior(
        squares(cupy, layout, state), cupy.asarray(np.tile(log_scale[:, None], TRAITS), dtype=np.float32), cupy.arange(records, dtype=np.int32) % len(density),
        cupy.asarray(np.tile(density, (TRAITS, 1, 1)), dtype=np.float32), cupy.asarray(np.tile(np.exp(grid - SIZE), (TRAITS, 1)), dtype=np.float32),
        **{name: cupy.asarray(np.stack([values] * TRAITS, axis=1 if name == "acting" else 0), dtype=np.float32) for name, values in more.items()},
    )
    # A person's covariates have 11 digits in these sums: each term is off by up to a 2,000th of itself, by chance, and what they explain by that over the root of the people.
    np.testing.assert_allclose(prior.squares.get(), np.stack([np.sum(own**2, axis=1) for own in rows], axis=1), rtol=2e-4, atol=1e-3)
    sampler = CardSampler(
        cupy, layout, state, prior, cupy.zeros((records, owner.size), dtype=np.float32), names=np.column_stack([owner, np.tile(np.arange(chains), TRAITS)]),
        sets=np.arange(owner.size) // shared, passes=PASSES, seed=5, before=before, numbers=len(more.get("rates", ())),
    )
    sampler.sizes[:] = SIZE
    return sampler, targets


def _left(problem, sampler: CardSampler, factors: np.ndarray) -> np.ndarray:
    """What each column's effects times its factor leave of everybody's start [column][person], as the cards hold it."""
    weights, residuals, rows = problem[-3:]
    columns = zip(sampler.state.owner.get(), factors, sampler.states(), strict=True)
    return np.stack([np.sqrt(weights[trait]) * (residuals[trait] - (factor * effect) @ rows[trait]) for trait, factor, effect in columns])


def _drift(problem, sampler: CardSampler) -> float:
    """How far a column's r is from what its effects leave of its start, over that start, among the people of the sampler's card; the largest."""
    here = sampler.state.share.people
    weights, residuals, rows = ([own[..., here.start : here.stop] for own in values] for values in problem[-3:])
    effect, found = sampler.effect.get(), []
    for column, trait in enumerate(sampler.state.owner.get()):
        left = sampler.state.residuals[column, : len(here)].get() / np.sqrt(np.where(weights[trait] > 0.0, weights[trait], np.inf))
        found.append(np.linalg.norm(left - (residuals[trait] - effect[:, column] @ rows[trait])) / np.linalg.norm(residuals[trait]))
    return max(found)


def _sampled(problem, density: np.ndarray, grid: np.ndarray, log_scale: np.ndarray, chains: int, burn: int, kept: int, beside: int = 1, **more):
    """Each chain's averages [``SUMS`` and the law's numbers][record][trait][chain], and those of its people's scores and their squares [2][trait][chain][person]."""
    sampler, _targets = _chains(problem, density, grid, log_scale, chains, beside=beside, **more)
    noise, records = np.repeat(NOISE, chains), log_scale.size
    on_card, scores = [cupy.asarray(own, dtype=np.float32) for own in problem[-1]], cupy.zeros((2, TRAITS, chains, PEOPLE))
    for number in range(burn + kept):
        if number == burn:
            sampler.restart()
        sampler.read(noise)
        for trait, own in enumerate(on_card if number >= burn else ()):
            score = sampler.effect[:, trait * chains : (trait + 1) * chains].T @ own
            scores[0, trait] += score
            scores[1, trait] += score**2
    assert np.all(sampler.visits() == PASSES * kept)
    assert _drift(problem, sampler) <= 1e-5
    return np.moveaxis(sampler.averages(), 0, 2).reshape(-1, records, TRAITS, chains), scores.get() / kept


def _off(each: np.ndarray, exact: np.ndarray) -> np.ndarray:
    """How far the chains' [record][chain] mean is from the ``exact`` one, in the standard errors that the chains' own differences give, and single precision's."""
    return (each.mean(axis=1) - exact) / np.hypot(each.std(axis=1, ddof=1) / np.sqrt(each.shape[1]), 1e-4 * np.abs(exact).max())


def _as_expected(table: np.ndarray, links: np.ndarray, expected: np.ndarray) -> None:
    """A piece's table and the partners in it, against its records' correlations."""
    count = len(expected)
    np.testing.assert_allclose(table[:count, :count] / 32767.0, expected, atol=1e-4)
    np.testing.assert_array_equal(table, table.T)
    assert not table[count:].any()
    np.testing.assert_array_equal(np.unpackbits(links.view(np.uint8), axis=1, bitorder="little"), (np.abs(table.astype(np.int64)) > int(LINKED * 32767)) & ~np.eye(len(table), dtype=bool))


def _weighed(problem, weights: np.ndarray) -> tuple:
    """The problem with other ``weights`` [trait][person]."""
    codes, group, sign, means, scales, covariates, _weights, residuals, _rows = problem
    design, own_rows, own_residuals = sign[:, None] * ((codes - means[:, None]) / scales[:, None])[group], [], []
    for root, residual in zip(np.sqrt(weights), residuals, strict=True):
        basis, own, left = np.linalg.qr((covariates * root).T)[0], design * root, residual * root
        own_rows.append(own - (own @ basis) @ basis.T)
        own_residuals.append(left - basis @ (basis.T @ left))
    return codes, group, sign, means, scales, covariates, weights, np.stack(own_residuals), own_rows


def _lacked(problem) -> tuple:
    """The problem with two measured traits that some people lack: the first one twentieth of them, and the second all of one ancestry and with them all carriers of the last record."""
    codes, covariates = problem[0], problem[5]
    counted = np.stack([np.random.default_rng(12).random(codes.shape[1]) > 0.05, (covariates[1] > 0.5) & (codes[-1] == codes[-1, 0])]).astype(np.float64)
    assert counted[0].mean() > 0.9 and 0.2 < counted[1].mean() < 0.5
    return _weighed(problem, counted)


def _yes_no(problem) -> tuple:
    """The problem with the weights of two yes/no traits: one that people of one ancestry have far more often, and one that only the people of ``_lacked``'s second trait can have, by a covariate."""
    chances = 1.0 / (1.0 + np.exp(np.stack([3.0 - 4.0 * problem[5][1], 1.0 - 1.5 * problem[5][2]])))
    return _weighed(problem, in_halves(chances * (1.0 - chances)) * np.stack([np.ones(chances.shape[1]), _lacked(problem)[6][1]]))


@pytest.mark.parametrize("devices", [(0,), (0, 0), pytest.param((0, 1), marks=pytest.mark.cuda(2))])
@pytest.mark.parametrize("dosages", (False, True))
@pytest.mark.parametrize("of", (_lacked, _yes_no))
def test_a_trait_s_tables_are_those_of_its_own_people(monkeypatch: pytest.MonkeyPatch, of: Callable, dosages: bool, devices: tuple[int, ...]) -> None:
    """By their weights, the very numbers that the reads take. A record that nobody of them carries has none. In everybody's tables some of these correlations are far off."""
    monkeypatch.setattr(card_sampler, "PIECE", 256)
    problem = of(_problem(600, 4, MANY, dosages))

    def work(share: Share) -> list[tuple[np.ndarray, ...]]:
        sampler, _targets = _chains(problem, np.ones((1, 1)), np.log([1e-3]), np.zeros(600), 1, beside=2, share=share)
        layout, found = sampler.layout, []
        for few, weights in zip(sampler._tables._few, sampler.state.weights.get(), strict=True):
            if few.roots is not None:
                np.testing.assert_array_equal(np.square(few.roots.get().astype(np.float32)), weights[few.places.get()])
        for number, (group, own) in enumerate(zip(layout.genotypes.groups, layout.own, strict=True)):
            layout.genotypes.open_group(group)
            state, (count, size) = sampler._tables, (own.stop - own.start, 256)
            tables, links = cupy.empty((2, count, size, size), dtype=np.int16), cupy.empty((2, count, size, size // 32), dtype=np.uint32)
            state.make(group, own, layout.homes[number], [0, 1], tables, links)
            for place in range(count):
                here = layout.numbers[number][group.starts[own.start + place] : group.starts[own.start + place + 1]]
                found.append((here, tables[:, place].get(), links[:, place].get(), layout.correlations[number][place].get()))
        return found

    pieces = [piece for of_card in Shares(cupy, devices, MANY).run(work) for piece in of_card]
    assert np.array_equal(np.sort(np.concatenate([piece[0] for piece in pieces])), np.arange(600))
    farthest = np.zeros(2)
    for trait, own in enumerate(problem[-1]):
        root = np.sqrt(np.sum(own**2, axis=1))
        unit = np.where(root[:, None] > 1e-6, own / np.where(root > 1e-6, root, 1.0)[:, None], 0.0)
        assert trait == 0 or np.any(root <= 1e-6)
        for here, tables, links, everybody in pieces:
            expected = unit[here] @ unit[here].T
            _as_expected(tables[trait], links[trait], expected)
            farthest[trait] = max(farthest[trait], np.abs(everybody[: here.size, : here.size] / 32767.0 - expected).max())
    print("everybody's correlations are off by", farthest)
    assert farthest[1] > 0.1


@pytest.mark.parametrize("devices", [(0,), (0, 0), pytest.param((0, 1), marks=pytest.mark.cuda(2))])
@pytest.mark.parametrize("on_host", (False, True))
def test_a_trait_s_own_tables_are_made_once_while_there_is_room(monkeypatch: pytest.MonkeyPatch, on_host: bool, devices: tuple[int, ...]) -> None:
    """On the card or, where it has none left, on the host; and again where one card has lost them, or once the people's weights are new. The draws are those of tables that are made at every read, to the bit."""
    monkeypatch.setattr(card_sampler, "PIECE", 256)
    problem, make, often = _lacked(_problem(1_100, 6, MANY)), Tables.make, []
    monkeypatch.setattr(Tables, "make", lambda tables, group, own, homes, traits, *into: (often.append(len(traits)), make(tables, group, own, homes, traits, *into))[1])

    def work(share: Share) -> tuple[list[int], np.ndarray]:
        counted = []
        sampler, _targets = _chains(problem, np.array([[0.9, 0.1]]), np.array([-12.0, -6.0]), np.zeros(1_100), 4, 2, 2, share=share)
        for number in range(8):
            if number == 4 and share.number == 0 and (broker := current_broker()) is not None:
                assert broker.evict_idle(HOST if on_host else device_pool(int(cupy.cuda.runtime.getDevice()))) > 0
            if number == 6:
                sampler.weighed()
            share.total(cupy.zeros(1))  # every card is here
            before = len(often)
            share.total(cupy.zeros(1))
            sampler.read(np.repeat(NOISE, 4))
            share.total(cupy.zeros(1))
            counted.append(sum(often[before:]) // share.count)
        return counted, sampler.states()

    every, states = Shares(cupy, devices, MANY).run(work)[0]
    if on_host:
        admit = MemoryBroker.admit
        monkeypatch.setattr(MemoryBroker, "admit", lambda broker, pool, *what, **more: admit(broker, pool, *what, **more) if pool == HOST else None)
    with memory_scope(detected_cards(len(set(devices)))):
        once, same = Shares(cupy, devices, MANY).run(work)[0]
    assert min(every) > 0 and once == [every[0], 0, 0, 0, every[4], 0, every[6], 0]
    np.testing.assert_array_equal(same, states)


def test_the_tables_are_the_records_correlations_without_the_covariates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(card_sampler, "PIECE", 256)
    codes, group, sign, means, scales, covariates, _weights, _residuals, (own, _own) = _problem(600, 4)
    adjusting = Covariates(cupy, cupy.asarray(np.pad(covariates, ((0, 0), (0, PADDED - PEOPLE))), dtype=np.float32))
    layout = Layout(cupy, PEOPLE, packed_genotypes(cupy, codes), means, scales, group, sign, adjusting, 1, 2)
    unit = own / np.linalg.norm(own, axis=1)[:, None]
    raw = np.corrcoef(sign[:, None] * codes[group])
    assert np.array_equal(np.sort(np.concatenate(layout.numbers)), np.arange(600))
    farthest = 0.0
    for blocks, members, tables, links in zip(layout.genotypes.groups, layout.members, layout.correlations, layout.links, strict=True):
        for table, linked, start, stop in zip(tables, links, blocks.starts[:-1], blocks.starts[1:], strict=True):
            here = members[start:stop].get()
            _as_expected(table.get(), linked.get(), unit[here] @ unit[here].T)
            farthest = max(farthest, np.abs(raw[np.ix_(here, here)] - unit[here] @ unit[here].T).max())
    assert farthest > 0.05  # else this problem wouldn't show a table that has them in it


@pytest.mark.parametrize(("beside", "of"), [(1, tuple), (2, tuple), (1, _lacked), (1, _yes_no)])
def test_normal_effects_have_the_closed_form_s_means_and_variances(monkeypatch: pytest.MonkeyPatch, beside: int, of: Callable) -> None:
    """Over four pieces, with a copy that a border parts from its record. Pieces that are drawn at once lose what they have in common by chance, which adds to the variance of people's
    scores at most about the effects that the data determine in the piece beside, for each person. Also with traits that some people lack, and with weights that differ much."""
    monkeypatch.setattr(card_sampler, "PIECE", 256)
    records, chains, variance = 1_024, 64, 1e-3
    problem, log_scale = of(_problem(records, 1)), np.random.default_rng(2).normal(0.0, 0.5, records)
    laws, scores = _sampled(problem, np.ones((1, 1)), np.log([variance]), log_scale, chains, 60, 300, beside)
    found = []
    for trait, (own, residual) in enumerate(zip(problem[-1], problem[-2], strict=True)):
        before = np.exp(log_scale) * variance
        inverse = np.linalg.inv(own @ own.T / NOISE[trait] + np.diag(1.0 / before))
        mean = inverse @ (own @ residual) / NOISE[trait]
        first, second = (np.sqrt(np.mean(_off(each[:, trait], exact) ** 2)) for each, exact in ((laws[0], mean), (laws[1] + laws[2], mean**2 + np.diagonal(inverse))))
        middle, spread = mean @ own, np.einsum("ij,ij->j", own, inverse @ own)
        people = np.mean(scores[1, trait] - 2.0 * middle * scores[0, trait] + middle**2) / np.mean(spread)
        known = np.sum(1.0 - np.diagonal(inverse) / before) * card_sampler.PIECE / records / PEOPLE
        print("beside", beside, "trait", trait, "means off", first, "second moments off", second, "people's variance over the exact one", people, "known a person", known)
        found.append((first, second, people, known))
    for first, second, people, known in found:
        assert first <= 1.2 and second <= 1.2
        assert -0.01 <= people - 1.0 <= 0.01 + 2.0 * (beside - 1) * known


@pytest.mark.parametrize("acts", (False, True))
def test_draws_of_nodes_and_trades_give_a_few_linked_records_the_exact_moments(acts: bool) -> None:
    """Three records of one run, copies of two of them, one negated, and one that tells the second trait nothing, in two classes and six nodes: all 46,656 combinations, each with its own Gaussian. With chances to act that differ, also the slopes of the log
    evidence in three numbers of the law, and a pass in each read that doesn't count."""
    chains, grid = 256, np.linspace(-14.0, -4.0, 6)
    density, log_scale = np.array([[0.5, 0.2, 0.1, 0.1, 0.06, 0.04], [0.8, 0.1, 0.05, 0.02, 0.02, 0.01]]), np.array([0.4, -0.3, 0.0, 0.6, -0.5, 0.2])
    problem, classes, more, chance = _problem(6, 3), np.arange(6) % 2, {}, np.ones((6, 6))
    rates, stretches = np.array([[0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0], [0.3, 0, 0, -0.2, 0, 0.1]]), np.array([[0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1], [1, 0.5, 0, 0, 0, -1]])
    if acts:
        acting, active = np.array([0.3, 0.05, 0.5, 0.9, 0.2, 0.1]), np.arange(6) >= 2
        chance = np.where(active, acting[:, None], 1.0 - acting[:, None])
        more = dict(acting=acting, acts=active, rates=rates, stretches=stretches, before=1)
    laws, _scores = _sampled(problem, density, grid, log_scale, chains, 200, 1_000, **more)
    places = np.array(list(itertools.product(range(grid.size), repeat=6)))
    variances, prior = np.exp(grid[places] + log_scale), np.log(density[classes, places] * chance[np.arange(6), places]).sum(axis=1)
    for trait, (own, residual) in enumerate(zip(problem[-1], problem[-2], strict=True)):
        score, gram = own @ residual / NOISE[trait], own @ own.T / NOISE[trait]
        inverse = np.linalg.inv(gram + np.eye(6) / variances[:, None, :])
        means = inverse @ score
        weight = prior + 0.5 * np.linalg.slogdet(inverse)[1] - 0.5 * np.log(variances).sum(axis=1) + 0.5 * means @ score
        weight = np.exp(weight - weight.max())
        weight /= weight.sum()
        second = means**2 + np.diagonal(inverse, axis1=1, axis2=2)
        slopes = [(f"slope {number}", weight @ (rate[places] + 0.5 * stretch[places] * (second / variances - 1.0)), own_slope)
                  for number, (rate, stretch, own_slope) in enumerate(zip(rates, stretches, laws[len(SUMS) :]))]
        assert len(slopes) == (3 if acts else 0)
        for what, exact, each in (("mean", weight @ means, laws[0]), ("second moment", weight @ second, laws[1] + laws[2]), *slopes):
            off = _off(each[:, trait], exact)
            print("trait", trait, what, "exact", exact, "found", each[:, trait].mean(axis=1), "off in standard errors", off)
            assert np.abs(off).max() <= 4.5
            enough = 0.01 if what.startswith("slope") else 0.03 * np.abs(exact).max()
            assert each[:, trait].std(axis=1, ddof=1).max() / np.sqrt(chains) <= enough


@pytest.mark.parametrize("acts", (False, True))
def test_yes_no_traits_have_the_moments_that_the_processors_chains_have(acts: bool) -> None:
    """Six linked records, one with twelve carriers of whom half are cases, for a disease of one person in 25 and for one of three in ten. Some nodes are narrow for all records, some wide for all, and
    some for a few. Both write the likelihood about no effects."""
    chains, passes, grid, everybody = 64, 5, np.linspace(-12.0, -1.0, 6), np.ones(PEOPLE, dtype=bool)
    density, log_scale, classes = np.array([[0.5, 0.2, 0.1, 0.1, 0.06, 0.04], [0.8, 0.1, 0.05, 0.02, 0.02, 0.01]]), np.array([0.4, -0.3, 0.0, 0.6, -0.5, 0.2]), np.arange(6) % 2
    more = dict(rates=np.array([[0, 0, 1, 1, 1, 1], [0.3, 0, 0, -0.2, 0, 0.1]]), stretches=np.array([[0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1]]))
    if acts:
        more |= dict(acting=np.array([0.3, 0.05, 0.5, 0.9, 0.2, 0.1]), acts=np.arange(6) >= 2)
    (codes, group, sign, means, scales, covariates, *_measured), rng = _problem(6, 3), np.random.default_rng(9)
    carriers, tile = np.flatnonzero(codes[-1] != np.bincount(codes[-1] + 127).argmax() - 127), CodeBlockTile(codes, means, scales, np, 1 << 24)
    assert carriers.size == 12
    references, rows, curves, expected = [], [], [], []
    for cases in (0.04, 0.3):
        odds = np.log(cases / (1.0 - cases)) + 0.6 * covariates[1] + 0.3 * (codes[0] - means[0]) / scales[0]
        labels = (rng.random(PEOPLE) < 1.0 / (1.0 + np.exp(-odds))).astype(np.float64)
        labels[carriers] = np.arange(12) % 2
        reference = about(labels, covariates.T, np.zeros(PEOPLE), everybody)
        reference = weighing(reference, covariates.T, in_halves(reference.weights))
        root, curve = np.sqrt(reference.weights), np.empty((len(CURVE), group.size))
        basis, own = np.linalg.qr((covariates * root).T)[0], (sign[:, None] * ((codes - means[:, None]) / scales[:, None])[group]) * root
        terms = terms_of(tile.host_codes, Asked.about(reference, covariates.T)).of(group, sign)
        in_units(np.stack([terms.pull, terms.bend, terms.share]), curve)
        references.append(reference)
        rows.append(own - (own @ basis) @ basis.T)
        curves.append(curve)
        law = Law(np.log(density), np.tile(grid, (2, 1)), log_scale, classes=classes.astype(np.uint8), **more)
        host = YesNoChains(
            Source(), Pieces([np.arange(group.size)]), group, sign, {0: Model.yes_no(Adjusted.alone(covariates.T), reference, law)},
            names=np.column_stack([np.zeros(chains, dtype=np.int64), np.arange(chains)]), sets=range(chains), passes=passes, seed=3, numbers=2,
        )
        for number in range(450):
            if number == 50:
                host.restart()
            read(host, {"tiles": [tile], "bounds": [(0, len(codes))]}, np.ones(chains))
        expected.append(host.averages())
    weights, residuals = np.stack([own.weights for own in references]), np.stack([own.residuals(covariates.T, own.predictor[None])[0] for own in references])
    sampler, _targets = _chains((codes, group, sign, means, scales, covariates, weights, residuals, rows), density, grid, log_scale, chains, **more)
    peaks = np.array([[yes_no_terms._peak(*own) for own in curve.T] for curve in curves])
    gains = [max(own[0] * peak - yes_no_terms._lost(peak, *own[1:]) for own, peak in zip(curve.T, of_trait)) for curve, of_trait in zip(curves, peaks)]
    terms = cupy.asarray(np.stack([curve.T for curve in curves], axis=1), dtype=np.float32)
    sampler.prior = replace(sampler.prior, likelihoods=Likelihoods(terms, np.abs(peaks).max(axis=1), np.array(gains)))
    wide = np.stack([np.exp(grid[:, None] + log_scale) * np.sum(own**2, axis=1) / curve[3] > yes_no_terms.NARROW for own, curve in zip(rows, curves)])
    assert not wide[:, 0].any() and wide[:, -1].all() and np.any(wide.any(axis=2) & ~wide.all(axis=2))
    for number in range(1_100):
        if number == 100:
            sampler.restart()
        sampler.read(np.ones(TRAITS * chains))
    found = sampler.averages().reshape(TRAITS, chains, -1, group.size)
    for trait, (own, theirs) in enumerate(zip(found, expected, strict=True)):
        for what, of_chain in (("mean", lambda sums: sums[:, 0]), ("second moment", lambda sums: sums[:, 1] + sums[:, 2]), ("slope 0", lambda sums: sums[:, 4]), ("slope 1", lambda sums: sums[:, 5])):
            one, other = of_chain(own), of_chain(theirs)
            error = np.hypot(one.std(axis=0, ddof=1), other.std(axis=0, ddof=1)) / np.sqrt(chains)
            off = (one.mean(axis=0) - other.mean(axis=0)) / np.hypot(error, 1e-4 * np.abs(other.mean(axis=0)).max())
            print("trait", trait, what, "card", one.mean(axis=0), "processors", other.mean(axis=0), "off in standard errors", off)
            assert np.abs(off).max() <= 4.5
            assert error.max() <= (0.01 if what.startswith("slope") else 0.05 * np.abs(other.mean(axis=0)).max())


def test_a_stopped_chain_goes_on_to_the_bit_after_a_new_size_and_a_read_of_a_part(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two chains add to each set, and pieces are drawn side by side: the order in which a card is done with them must not show."""
    monkeypatch.setattr(card_sampler, "PIECE", 256)
    problem, noise, factors = _problem(1_100, 6), np.array([1.0, 0.9, 1.1, 1.0, 1.3, 1.2, 1.4, 1.3]), np.linspace(0.7, 1.4, 8)
    density, grid, log_scale = np.array([[0.9, 0.1]]), np.array([-12.0, -6.0]), np.zeros(1_100)
    sampler, targets = _chains(problem, density, grid, log_scale, 4, 2, 2)
    sampler.read(noise)
    before = sampler.effect.get()
    np.testing.assert_array_equal(sampler.states(), before.T)
    sampler.resize(factors, _left(problem, sampler, factors))
    np.testing.assert_allclose(sampler.effect.get(), before * factors, rtol=1e-6)
    np.testing.assert_allclose(sampler.sizes, SIZE + 2.0 * np.log(factors))
    assert _drift(problem, sampler) <= 1e-5
    weights, residuals, rows = problem[-3:]
    owner, effect = sampler.state.owner.get(), sampler.effect.get()
    left = np.stack([residuals[trait] - effect[:, column] @ rows[trait] for column, trait in enumerate(owner)])
    explained = residuals[owner] - left
    np.testing.assert_allclose(sampler.measured(targets), [np.sum(values, axis=1) for values in (left**2, explained**2, explained * residuals[owner])], rtol=1e-4)
    sampler.restart()
    before, moving = sampler.effect.get(), sampler.rounds(2)[1]
    sampler.read(noise, moving)
    moved = np.isin(np.arange(1_100), np.concatenate([sampler.layout.members[group].get() for group in moving]))
    assert 0 < moved.sum() < 1_100
    assert all(len(blocks.blocks) == 2 for blocks in sampler.layout.genotypes.groups[:-1])  # else nothing is drawn side by side here
    np.testing.assert_array_equal(np.any(sampler.effect.get() != before, axis=1), moved)
    np.testing.assert_array_equal(np.isfinite(sampler.averages()).all(axis=(0, 1)), moved)
    assert _drift(problem, sampler) <= 1e-5
    held = sampler.held()
    other, _targets = _chains(problem, density, grid, log_scale, 4, 2, 2)
    other.go_on(held)
    for one in (sampler, other):
        for _read in range(3):
            one.read(noise)
    for name, values in sampler.held().items():
        np.testing.assert_array_equal(values, other.held()[name], err_msg=name)
    assert not np.array_equal(held["effect"], sampler.held()["effect"])
    # Who gathers the laws gets what the sums would have, and no sums are made.
    gathered = np.zeros_like(sampler.sums.get())

    def gather(number: int, laws: Any) -> None:
        for column, own in enumerate(np.moveaxis(laws.get(), 1, 0)):
            gathered[:, other.layout.members[number].get(), column // 2] += own

    for one in (sampler, other):
        one.restart()
    sampler.read(noise)
    other.read(noise, gather=gather)
    np.testing.assert_array_equal(other.states(), sampler.states())
    np.testing.assert_allclose(gathered, sampler.sums.get(), rtol=1e-6)
    assert "sums" not in other.held() and not other.visits().any()


def test_a_fit_s_chains_move_and_are_kept_by_themselves(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two fits whose reads come one after the other, and one that is taken up again beside another, have what they have in common reads."""
    monkeypatch.setattr(card_sampler, "PIECE", 256)
    problem, noise = _problem(1_100, 6), np.array([1.0, 0.9, 1.1, 1.0, 1.3, 1.2, 1.4, 1.3])
    laws = np.array([[0.9, 0.1]]), np.array([-12.0, -6.0]), np.zeros(1_100)
    (together, _targets), (apart, _targets) = (_chains(problem, *laws, 4, 2, 2) for _which in range(2))
    fits = [Own(slice(0, 4), slice(0, 2)), Own(slice(4, 8), slice(2, 4))]
    columns = [np.isin(np.arange(8), np.arange(8)[own.columns]) for own in fits]
    for part in (None, None, together.rounds(2)[1]):
        together.read(noise, part)
        for moves in columns:
            before = apart.states()[~moves]
            apart.read(noise, part, moves=moves)
            np.testing.assert_array_equal(apart.states()[~moves], before)
    for own in fits:
        for (name, values), expected in zip(apart.held(own).items(), together.held(own).values(), strict=True):
            np.testing.assert_array_equal(values, expected, err_msg=name)
        np.testing.assert_array_equal(apart.averages(own), together.averages(own))
        np.testing.assert_array_equal(apart.above(own), together.above(own))
    # The first one begins again from after two reads, while the other has gone on.
    kept = together.held(fits[0])
    together.read(noise)
    expected = together.held(fits[0])
    apart.read(noise, moves=columns[1])
    apart.go_on(kept, fits[0])
    apart.read(noise, moves=columns[0])
    for name, values in apart.held(fits[0]).items():
        np.testing.assert_array_equal(values, expected[name], err_msg=name)
    np.testing.assert_array_equal(apart.states(), together.states())
    together.restart(fits[0])
    assert not together.visits(fits[0]).any() and together.visits(fits[1]).any()


def test_a_record_that_varies_among_nobody_of_a_trait_keeps_its_law_and_moves_no_other() -> None:
    """Nobody who counts for the second trait carries the last record. Its variance there is that of the law alone, a wider law makes its effects larger by the root of that, and the
    trait's other records have the same bits however wide it is, for such an effect moves nobody's residual."""
    problem, density, grid, chains, wider = _problem(1_100, 6), np.array([[0.9, 0.1]]), np.array([-12.0, -6.0]), 4, 4.0
    second, noise, last = slice(chains, None), np.repeat(NOISE, chains), len(problem[0]) - 1  # the members after it are copies of other records

    def drawn(more: float) -> tuple[np.ndarray, np.ndarray]:
        log_scale = np.zeros(1_100)
        log_scale[last] = more
        sampler, _targets = _chains(problem, density, grid, log_scale, chains)
        first_square, second_square = sampler.prior.squares.get()[last]
        assert first_square > 0.0 and second_square == 0.0
        for _turn in range(3):
            sampler.read(noise)
        assert _drift(problem, sampler) <= 1e-5
        return sampler.states()[second], sampler.averages()[second]

    (narrow, narrow_sums), (wide, wide_sums) = drawn(0.0), drawn(wider)
    np.testing.assert_array_equal(np.delete(wide, last, axis=1), np.delete(narrow, last, axis=1))
    np.testing.assert_array_equal(np.delete(wide_sums, last, axis=2), np.delete(narrow_sums, last, axis=2))
    assert np.all(narrow[:, last] != 0.0)
    np.testing.assert_allclose(wide[:, last], np.exp(wider / 2.0) * narrow[:, last], rtol=1e-4)
    for sums, scale in ((narrow_sums, 1.0), (wide_sums, np.exp(wider))):
        assert np.all(sums[:, SUMS.index("mean"), last] == 0.0)
        np.testing.assert_allclose(sums[:, SUMS.index("variance"), last], scale * (density[0] @ np.exp(grid)), rtol=1e-4)


@pytest.mark.parametrize("devices", [(0, 0), (0, 0, 0), pytest.param((0, 1), marks=pytest.mark.cuda(2))])
@pytest.mark.parametrize("dosages", (False, True))
@pytest.mark.parametrize("lacked", (False, True))
def test_people_shared_among_cards_have_the_draws_of_one_card(monkeypatch: pytest.MonkeyPatch, lacked: bool, dosages: bool, devices: tuple[int, ...]) -> None:
    """The same bits, with copies, a trait of unequal weights or two that some people lack, and pieces drawn side by side."""
    monkeypatch.setattr(card_sampler, "PIECE", 256)
    problem = _problem(1_100, 6, MANY, dosages)
    problem, noise, factors = _lacked(problem) if lacked else problem, np.array([1.0, 0.9, 1.1, 1.0, 1.3, 1.2, 1.4, 1.3]), np.linspace(0.8, 1.2, 8)

    def work(share: Share) -> tuple[np.ndarray, ...]:
        sampler, targets = _chains(problem, np.array([[0.9, 0.1]]), np.array([-12.0, -6.0]), np.zeros(1_100), 4, 2, 2, share=share)
        layout = sampler.layout
        tables = [np.zeros((len(group.blocks), 256, 256), dtype=np.int16) for group in layout.genotypes.groups]
        for whole, own, group, found in zip(tables, layout.own, layout.genotypes.groups, layout.correlations, strict=True):
            for number, table in zip(range(own.start, own.stop), found.get(), strict=True):
                count = group.starts[number + 1] - group.starts[number]
                whole[number, :count, :count] = table[:count, :count]
        for number in range(3):
            sampler.read(noise)
            noises = sampler.measured(targets)
            if number == 0:
                sampler.resize(factors, _left(problem, sampler, factors))
        sampler.read(noise * noises[0] / noises[0].mean(), sampler.rounds(2)[1])
        assert _drift(problem, sampler) <= 1e-5
        averages = np.zeros((TRAITS * 4 // 2, len(SUMS), 1_100))
        averages[..., sampler.kept] = sampler.averages()
        return sampler.states(), noises, averages, np.concatenate(tables), sampler.state.residuals[:, : len(share.people)].get(), sampler.kept

    tables_of = CardSampler._tables_of

    def written_over(sampler: CardSampler, number: int, moving: np.ndarray) -> tuple:
        """The tables, after which memory of their size is taken and filled, as an exchange may do: what was given back too early is lost."""
        found, pieces = tables_of(sampler, number, moving), sampler.layout.own[number].stop - sampler.layout.own[number].start
        for wide, kind in ((256, np.int16), (256 // WORD, np.uint32)):
            cupy.empty((TRAITS, pieces, 256, wide), dtype=kind)[...] = 1
        return found

    one, shares = work(alone(MANY)), Shares(cupy, devices, MANY)
    monkeypatch.setattr(CardSampler, "_tables_of", written_over)
    found = shares.run(work)
    assert [len(share.people) for share in shares.cards] == ([CHUNK, CHUNK + 3_900] if len(devices) == 2 else [CHUNK, CHUNK, 3_900])
    for of_card in found[1:]:
        for values, first in zip(of_card[:2], found[0][:2], strict=True):
            np.testing.assert_array_equal(values, first)
    tables = np.stack([of_card[3] for of_card in found])
    assert np.all(np.count_nonzero(tables.any(axis=(2, 3)), axis=0) == 1) and tables.any(axis=(1, 2, 3)).all()  # each on one card alone, and every card draws
    assert np.array_equal(np.sort(np.concatenate([of_card[5] for of_card in found])), np.arange(1_100)) and all(of_card[5].size for of_card in found)  # and so are its sums
    averages, residuals = sum(of_card[2] for of_card in found), np.concatenate([of_card[4] for of_card in found], axis=1)
    apart = np.abs(found[0][0] - one[0]).max(axis=1) / one[0].std(axis=1)
    print("devices", devices, "dosages", dosages, "largest difference of an effect over their spread, by chain", apart)
    for name, values, expected in zip(("tables", "states", "noises", "averages", "residuals"), (tables.sum(axis=0), *found[0][:2], averages, residuals), (one[3], *one[:3], one[4]), strict=True):
        np.testing.assert_array_equal(values, expected, err_msg=name)


@pytest.mark.parametrize("lacked", (False, True))
@pytest.mark.parametrize("devices", [(0,), pytest.param((0, 1), marks=pytest.mark.cuda(2))])
def test_a_card_holds_no_more_than_was_counted_before(monkeypatch: pytest.MonkeyPatch, devices: tuple[int, ...], lacked: bool) -> None:
    """The layout and the sampler after a read, and with its averages the most there ever was. The count isn't far above either: it decides whether a fit begins."""
    monkeypatch.setattr(card_sampler, "PIECE", 256)
    problem, chains, noise = _problem(3_000, 6, MANY), 16, np.repeat(NOISE, 16)
    records, covariates = problem[1].size, len(problem[5])
    problem = _lacked(problem) if lacked else problem

    def work(share: Share) -> tuple[int, int, int]:
        pool = cupy.get_default_memory_pool()
        pool.free_all_blocks()
        before = pool.used_bytes()
        sampler, _targets = _chains(problem, np.array([[0.9, 0.1]]), np.array([-12.0, -6.0]), np.zeros(records), chains, 8, share=share)
        sampler.read(noise)
        held = pool.used_bytes() - before
        sampler.averages()
        given = sampler.layout.genotypes.packed.held
        return held - given, pool.total_bytes() - before - given, given

    counted = laid_out_bytes(MANY, records, covariates, TRAITS * chains, len(devices)) + sampler_bytes(
        MANY, records, covariates, TRAITS, chains, chains // 8, lacked=TRAITS if lacked else 1, cards=len(devices),
    )
    for held, most, given in Shares(cupy, devices, MANY).run(work):
        print("devices", devices, "held", held, "most", most, "counted", counted, "genotypes", given)
        assert held <= counted <= 1.5 * most


def test_a_card_that_fails_ends_the_others_waiting() -> None:
    shares = Shares(cupy, (0, 0), MANY)

    def work(share: Share) -> object:
        if share.number:
            raise ValueError("this card")
        return share.total(cupy.ones(3))

    with pytest.raises(ValueError, match="this card"):
        shares.run(work)
    assert [found.tolist() for found in shares.run(lambda share: share.total(cupy.full(2, 1.0 + share.number)))] == [[3.0, 3.0]] * 2
