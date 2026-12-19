"""The sampler of measured traits (``posterior_chains``), whole, against posteriors that are small enough to be summed over all widths of the effects, overall sizes and noise variances."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp

from sv_pgs import posterior_chains
from sv_pgs.code_products import CodeBlockTile
from sv_pgs.covariates import covariate_whitener, shared_covariates
from sv_pgs.posterior_chains import Posterior, _Beginning, _Sampling
from sv_pgs.side_by_side import PassCount, side_by_side
from tests.test_piece_chains import Tiled, adjusting, chains_over

CHAINS, STATES = 16, 250
WIDTHS, CHANCES = np.log([1e-3, 0.1]), np.log([0.7, 0.3])


def size_prior(place: float) -> float:
    """Of the log size less the log noise."""
    return -0.5 * ((place + 1.0) / 1.2) ** 2


def two_traits(seed: int) -> list[SimpleNamespace]:
    """Six records in two blocks, near copies of each other within each, in 300 people. Each trait is measured in about 200 of them, mostly those on one side of a covariate that the records follow."""
    rng, people = np.random.default_rng(seed), 300
    side = np.where(rng.random(people) < 0.5, -1, 1)
    first = rng.integers(-60, 61, (2, people))
    codes = np.stack([np.where(rng.random(people) < 0.85, way * first[block], rng.integers(-60, 61, people)) + 20 * side for block in range(2) for way in (1, 1, -1)]).astype(np.int8)
    middle, scale, covariates = codes.mean(axis=1), codes.std(axis=1), np.column_stack([np.ones(people), side + rng.normal(0.0, 0.3, people)])
    records, training = (codes.T - middle) / scale, np.column_stack([rng.random(people) < np.where(way * side > 0, 0.9, 0.45) for way in (1, -1)])
    outcomes = records @ np.array([[0.25, 0.0], [0.0, 0.0], [0.0, -0.2], [0.0, 0.0], [0.15, 0.2], [0.0, 0.0]]) + 0.5 * side[:, None] + rng.standard_normal((people, 2))
    adjusted, traits = shared_covariates(covariates, np.ones((2, 2), dtype=bool), training), []
    for (own, _coefficients), mask, outcome in zip(adjusted, training.T.astype(np.float64), outcomes.T, strict=True):
        basis = own.own * mask[:, None] @ covariate_whitener(np, own.own * mask[:, None])
        design, target = (values - basis @ (basis.T @ values) for values in (records * mask[:, None], outcome * mask))
        problem = dict(
            tiles=[CodeBlockTile(codes[at], middle[at], scale[at], np, 1 << 24) for at in (slice(3), slice(3, 6))], bounds=[(0, 3), (3, 6)],
            member_blocks=[np.arange(3), np.arange(3, 6)], group=np.arange(6), sign=np.ones(6), classes=np.zeros(6, dtype=np.int64), covariates=covariates, masks=mask[None], residuals=target[None], grid=WIDTHS[None, None], log_density=CHANCES[None, None],
            log_scale=np.zeros((6, 1)), squares=np.sum(design**2, axis=0)[:, None],
        )
        traits.append(SimpleNamespace(problem=problem, own=own, model=adjusting(problem, own), design=design, target=target, degrees=int(mask.sum()) - 2, scored=records[:40]))
    return traits


def exact(trait: SimpleNamespace) -> dict[str, np.ndarray]:
    """The effects' mean and variance, the variance of people's scores and the mean noise variance."""
    gram, products, whole, nodes = trait.design.T @ trait.design, trait.design.T @ trait.target, trait.target @ trait.target, np.indices((2,) * 6).reshape(6, -1).T
    logs, parts = np.linspace(-1.0, 1.0, 41), []
    noise = np.exp(logs)[:, None]
    for size in np.linspace(-9.0, 6.0, 61):
        log_variance = WIDTHS[nodes] + size
        inverse = np.linalg.inv(gram / noise[:, :, None, None] + np.exp(-log_variance)[:, :, None] * np.eye(6))
        means = inverse @ products / noise[:, :, None]
        log_weight = CHANCES[nodes].sum(axis=1) - 0.5 * log_variance.sum(axis=1) + 0.5 * np.linalg.slogdet(inverse)[1] + 0.5 * means @ products / noise
        log_weight += (size_prior(size - logs) - 0.5 * trait.degrees * logs)[:, None] - 0.5 * whole / noise
        top = logsumexp(log_weight)
        weight = np.exp(log_weight - top)
        together = np.einsum("nc,ncij->ij", weight, inverse) + np.einsum("nc,nci,ncj->ij", weight, means, means)
        parts.append((top, np.einsum("nc,nci->i", weight, means), together, float(weight.sum(axis=1) @ noise[:, 0])))
    tops, means, togethers, noises = map(np.array, zip(*parts))
    share = np.exp(tops - logsumexp(tops))
    mean = share @ means
    covariance = np.tensordot(share, togethers, axes=1) - np.outer(mean, mean)
    return {"mean": mean, "variance": np.diagonal(covariance), "scores": np.einsum("ij,jk,ik->i", trait.scored, covariance, trait.scored), "noise": share @ noises}


def sampled(traits: list[SimpleNamespace], reads: int, seed: int, paired: int) -> list[Posterior]:
    """Each trait's, all in the same reads. The one of number ``paired`` has its chains in pairs."""
    found: dict[int, Posterior] = {}

    def run(number: int, seat) -> None:
        trait, sets = traits[number], np.arange(CHAINS) * 2 // CHAINS
        read = SimpleNamespace(
            gaussian=SimpleNamespace(count=PassCount()), degrees=trait.degrees, target=trait.target, labels=None, noise=1.0, explained=lambda effects: (trait.design @ effects).T,
        )

        def begun() -> _Beginning:
            return _Beginning(
                chains=lambda: chains_over(trait.problem, {0: (trait.model, CHAINS)}, source=seat, sets=sets, passes=2, seed=seed, paired=number == paired),
                noise=np.ones(CHAINS), priors=[size_prior] * CHAINS, expected=np.ones((1, 6)),
            )

        found[number] = _Sampling(read, np.empty((6, CHAINS * STATES), dtype=np.float32), [seed, 0], 50).posterior(begun)

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(posterior_chains, "READS", reads)
        side_by_side(Tiled(traits[0].problem), range(len(traits)), len(traits), run)
    return [found[number] for number in range(len(traits))]


def away(trait: SimpleNamespace, found: Posterior) -> dict[str, float]:
    """How far the sampler is from the exact posterior at most: a mean in its posterior deviations, the others as a share."""
    wanted, scores = exact(trait), trait.scored @ found.draws
    return {
        "mean": float(np.max(np.abs(found.mean - wanted["mean"]) / np.sqrt(wanted["variance"]))), "variance": float(np.max(np.abs(found.variance / wanted["variance"] - 1.0))),
        "scores": float(np.max(np.abs(scores.var(axis=1) / wanted["scores"] - 1.0))), "noise": abs(found.noise / float(wanted["noise"]) - 1.0),
    }


@pytest.mark.parametrize("paired", [0, 1])
def test_two_traits_sampled_in_the_same_reads_have_their_exact_posteriors(paired: int) -> None:
    """Each in its own people, with its noise and the overall size of its effects drawn, one with chains in pairs and the other with single ones."""
    traits = two_traits(1)
    for number, (trait, found) in enumerate(zip(traits, sampled(traits, 3_000, 5, paired), strict=True)):
        off = away(trait, found)
        assert off["mean"] < 0.06 and off["variance"] < 0.1 and off["scores"] < 0.15 and off["noise"] < 0.01, (number, off)


def test_a_fit_whose_residuals_are_not_what_its_effects_leave_stops() -> None:
    """The chains' own steps agree with each other here, whichever way round a record counts: only the genotypes tell that the effects they leave belong to other records than those they were drawn for."""
    trait, _other = two_traits(3)
    sampled([trait], STATES, 4, paired=0)
    trait.design = trait.design * np.array([1.0, 1.0, 1.0, 1.0, -1.0, 1.0])
    with pytest.raises(FloatingPointError, match="aren't what their effects leave"):
        sampled([trait], STATES, 4, paired=0)


@pytest.mark.parametrize("away", [0.0, 3.0])
def test_chains_read_on_until_the_size_of_their_score_is_certain(away: float) -> None:
    """Free chains of a known spread. They are certain where they began at home, not where that was three deviations of their size away or where a pair stands apart."""
    random = np.random.default_rng(7)
    sizes, products = 0.2 * random.standard_normal((64, CHAINS)), 10.0 + random.standard_normal((64, CHAINS))
    moved = np.ones((64, CHAINS), dtype=bool)
    assert posterior_chains._certain(products, sizes, np.full(CHAINS, 0.2 * away), moved, 2) == (away == 0.0)
    apart = products + np.where(np.arange(CHAINS) < 2, 4.0, 0.0)
    assert not posterior_chains._certain(apart, sizes, np.zeros(CHAINS), moved, 2)
    # A score whose size hardly depends on theirs is certain wherever they began.
    assert posterior_chains._certain(10.0 + 0.01 * (products - 10.0), sizes, np.full(CHAINS, 0.2 * away), moved, 2)


def test_chains_read_on_while_those_at_their_first_size_pull_the_mean() -> None:
    """One chain of every pair stands where it began for half the reads, so that the pairs agree with each other: only the marks tell that the mean isn't the posterior's."""
    random = np.random.default_rng(7)
    sizes, products = 0.2 * random.standard_normal((64, CHAINS)), 10.0 + random.standard_normal((64, CHAINS))
    moved = np.ones((64, CHAINS), dtype=bool)
    moved[:32, ::2] = False
    pulled = products + np.where(moved, 0.0, 4.0)
    assert posterior_chains._certain(pulled, sizes, np.zeros(CHAINS), np.ones_like(moved), 2)
    assert not posterior_chains._certain(pulled, sizes, np.zeros(CHAINS), moved, 2)
    # Where they stood makes no difference to this score, and without a chain that has moved nothing is known.
    assert posterior_chains._certain(products, sizes, np.zeros(CHAINS), moved, 2)
    assert not posterior_chains._certain(products, sizes, np.zeros(CHAINS), np.zeros_like(moved), 2)
