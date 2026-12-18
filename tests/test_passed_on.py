"""Yes/no traits' chains of which some have what others pass on (``piece_chains.Kin``), against integrals over their effects."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from sv_pgs.code_products import CodeBlockTile
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.piece_chains import SUMS, Kin, PieceChains, chains_of
from sv_pgs.piece_sweeps import Pieces, entering
from sv_pgs.shared_covariates import Adjusted
from sv_pgs.yes_no_terms import about
from tests.test_piece_chains import read
from tests.test_piece_sweeps import Source

CHANCES, VARIANCES = np.array([0.8, 0.15, 0.05]), np.array([1e-8, 0.05, 1.0])
"""The law of an effect per allele. Under the first node a record doesn't act."""
SHARE, CHAINS = 0.4, 16


def chains_over(alleles: np.ndarray, labels: np.ndarray, follows: np.ndarray, reads: int, burn: int = 100, after: Callable[[PieceChains, int], None] | None = None,
                covariates: np.ndarray | None = None) -> tuple[PieceChains, np.ndarray, np.ndarray, dict]:
    """``CHAINS`` of each of the traits with these ``labels`` [traits, people] over the ``alleles`` [records, people], where each trait has ``follows`` [traits, traits] of what the others pass on: they, the
    sums' averages per allele [traits, chains, ``SUMS``, records], how large one allele is, and what ``read`` takes. ``after`` is called after every read. The
    ``covariates`` [people, columns] are an intercept unless told."""
    traits, people = labels.shape
    covariates = np.ones((people, 1)) if covariates is None else covariates
    codes = (alleles * CODES_PER_DOSAGE - CODES_PER_DOSAGE).astype(np.int8)
    means, scales, everybody = codes.mean(axis=1), codes.std(axis=1), np.ones(people, dtype=bool)
    deviation, none, records = scales / CODES_PER_DOSAGE, np.zeros((alleles.shape[0], 1)), np.arange(alleles.shape[0])
    references = {trait: about(own, covariates, np.zeros(people), everybody) for trait, own in enumerate(labels)}
    parts = [
        chains_of(entering(
            Pieces([records]), masks=np.sqrt(own.weights)[None], residuals=own.residuals(covariates, own.predictor[None]), columns=np.arange(covariates.shape[1]), factors=[own.factor],
            classes=np.zeros(records.size, dtype=np.int64), log_density=np.log(CHANCES)[None, None], grid=np.log(VARIANCES)[None, None], log_scale=2.0 * np.log(deviation)[:, None], squares=none, mean=none,
            shift=none,
        ), CHAINS) for own in references.values()
    ]
    names = np.array([(trait, chain) for trait in range(traits) for chain in range(CHAINS)])
    chains = PieceChains(Source(), records, np.ones(records.size), [Adjusted.alone(covariates)] * traits, parts, names=names, sets=range(len(names)), passes=10, seed=3, yes_no=references)
    for trait in range(traits):
        chains.laws[trait] = chains.laws[trait]._replace(acting=np.full(records.size, CHANCES[1:].sum()), acts=np.array([False, True, True]), log_density=np.log([[1.0, *(CHANCES[1:] / CHANCES[1:].sum())]]))
    chains.relate(np.kron(follows, np.eye(CHAINS)), np.full(len(names), SHARE), np.ones(len(names)))
    problem = {"tiles": [CodeBlockTile(codes, means, scales, np, 1 << 24)], "bounds": [(0, records.size)]}
    for turn in range(burn + reads):
        if turn in (10, burn // 2):
            for trait, own in enumerate(labels):
                chains.write_about(trait, about(own, covariates, chains.predictors(trait).mean(axis=0), everybody))
        if turn == burn:
            chains.restart()
        read(chains, problem, np.ones(len(names)))
        if after is not None:
            after(chains, turn)
    has = chains.effect + chains.follows @ (chains.passed * chains.effect.astype(np.float64))
    for trait in range(traits):
        left = chains.predictors(trait) - has[trait * CHAINS : (trait + 1) * CHAINS] @ ((codes - means[:, None]) / scales[:, None])
        left -= np.linalg.lstsq(covariates, left.T, rcond=None)[0].T @ covariates.T
        assert np.abs(left).max() < 1e-2, "the residuals are not those of all that a chain has"
    return chains, chains.averages().reshape(traits, CHAINS, len(SUMS), -1) / deviation, deviation, problem


def height(alleles: np.ndarray, labels: np.ndarray, effects: np.ndarray) -> np.ndarray:
    """The log likelihood of ``effects`` [..., records] beside the best intercept, less that of none."""
    kinds, which = np.unique(alleles, axis=1, return_inverse=True)
    people, cases = np.bincount(which.ravel()).astype(np.float64), np.bincount(which.ravel(), weights=labels)
    along = effects @ kinds
    level = np.full((*along.shape[:-1], 1), np.log(cases.sum() / (people - cases).sum()))
    for _step in range(60):
        chance = 1.0 / (1.0 + np.exp(-(along + level)))
        level += np.clip((cases.sum() - (people * chance).sum(axis=-1, keepdims=True)) / (people * chance * (1.0 - chance)).sum(axis=-1, keepdims=True), -1.0, 1.0)
    found = (cases * (along + level) - people * np.logaddexp(0.0, along + level)).sum(axis=-1)
    return found - (cases * np.log(cases.sum() / people.sum()) + (people - cases) * np.log1p(-cases.sum() / people.sum())).sum()


def acting(effect: np.ndarray) -> np.ndarray:
    """The density of an effect that acts, times its chance to."""
    return (CHANCES[1:] / np.sqrt(2.0 * np.pi * VARIANCES[1:]) * np.exp(-0.5 * np.square(effect[..., None]) / VARIANCES[1:])).sum(axis=-1)


def close(averages: np.ndarray, wanted: np.ndarray) -> None:
    """The chains' means [traits, chains, records] are the ``wanted`` ones, but for the sampling error."""
    found, error = averages.mean(axis=1), averages.std(axis=1, ddof=1) / np.sqrt(CHAINS)
    assert np.all(np.abs(found - wanted) < 4.5 * error + 2e-3), (found.round(4), wanted.round(4), error.round(5))
    assert error.max() < 0.03, error


def test_an_effect_is_heard_by_all_that_have_it() -> None:
    """Three traits, the last one with some of both others' effects, and two records that aren't linked: one that few people have, whose likelihoods are far from parabolas, and a common one."""
    rng, people = np.random.default_rng(4), 6_000
    alleles = np.stack([np.arange(people) < 40, rng.binomial(2, 0.3, people)]).astype(np.int64)
    alleles[1, :40] = np.repeat([0, 1, 2], [20, 16, 4])  # as in everybody: by chance alone the two would be linked enough to be seen
    follows, given = np.array([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [-0.5, 0.6, 0.0]]), np.array([[1.0, 0.2], [1.2, 0.25], [0.5, -0.1]])
    labels = (rng.random((3, people)) < 1.0 / (1.0 + np.exp(-(given @ alleles + np.array([[-1.0], [-2.5], [-4.0]]))))).astype(np.float64)
    averages = chains_over(alleles, labels, follows, 400)[1]
    wanted = np.empty((3, 2))
    for record in range(2):
        half = 6.0 if record == 0 else 1.5
        effect, far = np.linspace(-half, half, 1_201), np.linspace(-3.0 * half, 3.0 * half, 3_601)
        mass, heights = acting(effect) * (effect[1] - effect[0]), [height(alleles[[record]], own, far[:, None]) for own in labels]

        def says(trait: int, at: np.ndarray) -> np.ndarray:
            return np.exp(np.interp(at, far, heights[trait]))

        # What the last trait's people say about what it has from the others, with its own effect summed over; and that times all it has.
        beside = far[:, None] + effect
        last = np.stack([CHANCES[0] * far**power * says(2, far) + (says(2, beside) * beside**power) @ mass for power in (0, 1)])
        found = np.zeros(4)  # the evidence, then times each trait's effect
        for chance, first in ((1.0 - SHARE, None), (SHARE, effect)):
            given_on = np.zeros(1) if first is None else first
            sums = np.zeros((3, given_on.size))  # over what the second trait has of its own: 1, its effect, the last one's effect
            for own_chance, passes in ((1.0 - SHARE, False), (SHARE, True)):
                has = 0.8 * given_on[:, None] + effect
                heard = [np.interp(-0.5 * given_on[:, None] + (0.6 * effect if passes else 0.0), far, one) for one in last]
                for number, values in enumerate((heard[0], heard[0] * has, heard[1])):
                    sums[number] += own_chance * (says(1, has) * values) @ mass
            still = [np.interp(-0.5 * given_on, far, one) * says(1, 0.8 * given_on) * CHANCES[0] for one in last]
            sums += np.stack([still[0], still[0] * 0.8 * given_on, still[1]])
            own = chance * mass * says(0, effect)
            if first is None:
                found += np.array([own.sum() * sums[0, 0], own @ effect * sums[0, 0], own.sum() * sums[1, 0], own.sum() * sums[2, 0]]) + CHANCES[0] * np.array([sums[0, 0], 0.0, sums[1, 0], sums[2, 0]])
            else:
                found += np.array([own @ sums[0], (own * effect) @ sums[0], own @ sums[1], own @ sums[2]])
        wanted[:, record] = found[1:] / found[0]
    close(averages[:, :, SUMS.index("mean")], wanted)


@pytest.mark.parametrize("link", [0.9, -0.9])
def test_linked_records_trade_what_they_pass_on(link: float) -> None:
    """Two traits, two linked records: the second trait's few cases say which of them acts in both."""
    rng, people = np.random.default_rng(5), 4_000
    first = rng.binomial(2, 0.4, people)
    alleles = np.stack([first, np.where(rng.random(people) < abs(link), first if link > 0.0 else 2 - first, rng.binomial(2, 0.4, people))])
    labels = (rng.random((2, people)) < 1.0 / (1.0 + np.exp(-(np.array([[0.2], [0.35]]) * first + np.array([[-1.0], [-3.0]]))))).astype(np.float64)
    averages = chains_over(alleles, labels, np.array([[0.0, 0.0], [1.0, 0.0]]), 400)[1]
    effect = np.linspace(-1.5, 1.5, 151)
    step, zero, middle = effect[1] - effect[0], np.arange(151) == 75, 75
    grid = np.stack(np.meshgrid(effect, effect, indexing="ij"), axis=-1)
    leader, follower = (np.exp(height(alleles, own, grid)) for own in labels)
    # From what the second trait has from the first [rows] to all that it has [columns].
    onward = CHANCES[0] * np.eye(151) + acting(effect[None] - effect[:, None]) * step
    heard = np.stack([onward @ (follower * factor) @ onward.T for factor in (1.0, grid[..., 0], grid[..., 1])])
    private, passed = CHANCES[0] * zero + (1.0 - SHARE) * acting(effect) * step, SHARE * acting(effect) * step
    whole = np.stack([
        leader * (private[:, None] * private * one[middle, middle] + passed[:, None] * private * one[:, [middle]] + private[:, None] * passed * one[middle] + passed[:, None] * passed * one) for one in heard
    ])
    evidence = whole[0].sum()
    close(averages[:, :, SUMS.index("mean")], np.array([[(whole[0] * grid[..., record]).sum() for record in range(2)], [whole[1].sum(), whole[2].sum()]]) / evidence)


def test_chains_go_side_by_side_only_where_none_moves_what_another_reads() -> None:
    follows = np.zeros((6, 6))
    follows[1, 0] = follows[2, 0] = follows[2, 1] = follows[4, 3] = 0.5
    kin = Kin.of(follows, np.full(6, 0.5), np.linspace(0.5, 1.0, 6))
    assert kin.share.tolist() == [0.5] * 6 and kin.left.tolist() == np.linspace(0.5, 1.0, 6).tolist()
    assert sorted(kin.turns.tolist()) == list(range(6))
    for first, last in zip(kin.ends[:-1], kin.ends[1:]):
        reached = [{chain, *kin.who[kin.first[chain] : kin.first[chain + 1]]} for chain in kin.turns[first:last].tolist()]
        assert sum(map(len, reached)) == len(set.union(*reached))
    for chain in range(6):
        own = slice(kin.first[chain], kin.first[chain + 1])
        np.testing.assert_array_equal(kin.weight[own], follows[kin.who[own], chain])
    assert kin.turns[0] == 0 and kin.ends[1] == 3, "leaders first, and the unrelated beside them"


def test_relations_move_what_a_chain_has_at_once() -> None:
    """With other relations the residuals are those of the new effects, before any read."""
    rng, people = np.random.default_rng(6), 2_000
    alleles = rng.binomial(2, 0.3, (3, people))
    labels = (rng.random((2, people)) < np.array([[0.3], [0.1]])).astype(np.float64)
    chains, *_rest = chains_over(alleles, labels, np.array([[0.0, 0.0], [0.7, 0.0]]), 20, burn=20)
    before, given = chains.predictors(1), np.kron(np.array([[0.0, 0.0], [-0.4, 0.0]]), np.eye(CHAINS))
    chains.relate(given, np.full(2 * CHAINS, SHARE), np.ones(2 * CHAINS))
    codes = alleles - alleles.mean(axis=1)[:, None]
    change = -1.1 * (chains.passed[:CHAINS] * chains.effect[:CHAINS].astype(np.float64)) @ (codes / codes.std(axis=1)[:, None])
    np.testing.assert_allclose(np.ptp(chains.predictors(1) - before - change, axis=1), 0.0, atol=5e-3)
