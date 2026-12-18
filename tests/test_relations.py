"""The relations between yes/no traits (``relations``): each against its integral, and found or not found from the traits' people."""
from __future__ import annotations

import numpy as np

from sv_pgs.relations import Relations
from sv_pgs.yes_no_terms import about
from tests.test_passed_on import CHAINS, chains_over


def cohort(alleles: np.ndarray, effects: np.ndarray, levels: list[float], rng: np.random.Generator) -> np.ndarray:
    """Labels [traits, people] with these ``effects`` [traits, records] per allele."""
    return (rng.random((len(effects), alleles.shape[1])) < 1.0 / (1.0 + np.exp(-(effects @ (alleles - alleles.mean(axis=1)[:, None]) + np.array(levels)[:, None])))).astype(np.float64)


def test_a_relation_is_drawn_from_the_likelihood_of_all_people() -> None:
    """The effects are held. Each joint chain's relation then has a posterior of one number, which can be summed over."""
    rng, people = np.random.default_rng(7), 3_000
    alleles, given = rng.binomial(2, 0.3, (4, people)), np.array([[0.5, -0.4, 0.0, 0.3], [0.25, -0.2, 0.0, 0.1]])
    labels, covariates = cohort(alleles, given, [-0.8, -2.5], rng), np.column_stack([np.ones(people), alleles[0] + rng.normal(0.0, 0.5, people)])
    chains, *_rest = chains_over(alleles, labels, np.zeros((2, 2)), 5, burn=30, covariates=covariates)
    references = {trait: about(own, covariates, chains.predictors(trait).mean(axis=0), np.ones(people, dtype=bool)) for trait, own in enumerate(labels)}
    for trait, reference in references.items():
        chains.write_about(trait, reference)
    relations = Relations(chains, labels, references, covariates, seed=1)
    assert relations.order.tolist() == [0, 1]
    relations.often[:], relations.centre[:], relations.spread[:] = 0.5, 0.2, 0.25
    weights, place, step = references[1].weights, np.linspace(-3.0, 3.0, 2_001), 3.0e-3
    wanted = np.empty((2, CHAINS))
    for chain, (odds, score) in enumerate(zip(chains.predictors(1), chains.handed[:, :CHAINS].T.astype(np.float64))):
        along = score - covariates @ np.linalg.solve(covariates.T @ (weights[:, None] * covariates), covariates.T @ (weights * score))
        likelihood = np.array([(labels[1] * (odds + at * along) - np.logaddexp(0.0, odds + at * along)).sum() for at in place])
        likelihood -= likelihood[1_000]
        slab = np.exp(likelihood - 0.5 * np.square(place - 0.2) / 0.25) / np.sqrt(2.0 * np.pi * 0.25) * step
        wanted[:, chain] = slab.sum() / (1.0 + slab.sum()), slab @ place / (1.0 + slab.sum())
    draws = np.empty((3_000, CHAINS))
    for turn in range(draws.shape[0]):
        relations.draw(learn=False)
        draws[turn] = relations.weight[:, 1, 0]
    blocks = np.stack([draws != 0.0, draws]).reshape(2, 30, 100, CHAINS).mean(axis=2)
    found, error = blocks.mean(axis=1), blocks.std(axis=1, ddof=1) / np.sqrt(30)
    assert np.all(np.abs(found - wanted) < 5.0 * error + 5e-3), (found.round(3), wanted.round(3), error.round(4))
    assert np.ptp(wanted[1]) > 0.02 and wanted[0].min() < 0.999, "the test has to tell the chains apart"


def test_relatives_are_found_and_strangers_are_not() -> None:
    """Three traits have most of their effects in common, the third with few cases, and a fourth has none of them. The third one's score gets better, and nobody is taken for a relative who isn't."""
    rng, people = np.random.default_rng(8), 8_000
    alleles = rng.binomial(2, 0.3, (60, people))
    common, own = (np.where(rng.random((4, 60)) < 0.2, rng.normal(0.0, 0.4, (4, 60)), 0.0) for _which in range(2))
    effects = common[[0, 0, 0, 1]] + 0.4 * own
    labels = cohort(alleles, effects, [-0.8, -1.8, -4.5, -1.0], rng)
    apart = chains_over(alleles, labels, np.zeros((4, 4)), 150, burn=60)[1][:, :, 0].mean(axis=1)
    relations = list[Relations]()

    def draw(chains, turn: int) -> None:
        if not relations:
            relations.append(Relations(chains, labels, chains.references, np.ones((people, 1)), seed=2))
        relations[0].about(chains.references)
        relations[0].draw()
        if turn >= 60:
            weights.append(relations[0].weight.mean(axis=0))

    weights = list[np.ndarray]()
    together = chains_over(alleles, labels, np.zeros((4, 4)), 150, burn=60, after=draw)[1][:, :, 0].mean(axis=1)
    order, found = relations[0].order, np.zeros((4, 4))
    found[np.ix_(order, order)] = np.mean(weights, axis=0)
    design = alleles - alleles.mean(axis=1)[:, None]

    def r2(means: np.ndarray) -> np.ndarray:
        return np.array([np.corrcoef(one @ design, true @ design)[0, 1] ** 2 for one, true in zip(means, effects)])

    alone, better = r2(apart), r2(together)
    assert found[1, 0] > 0.5 and found[2, :2].sum() > 0.4, found.round(2)
    assert np.abs(found[3]).max() < 0.15 and np.abs(found[:, 3]).max() < 0.15, found.round(2)
    assert better[2] > alone[2] + 0.1 and np.all(better > alone - 0.02), (alone.round(3), better.round(3))
