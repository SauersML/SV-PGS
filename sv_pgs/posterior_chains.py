"""A trait's posterior given the shape of its learned prior, by sampling: the average of its effects and states of its chains.

Between linked records the posterior has many far modes, and any solution of a mean-field ascent is one of them. A Gibbs chain (``piece_chains``) goes from one to the next. What is averaged are the
means that each effect has given the others, which vary less than the effects drawn. The chains start where those stand that learned the trait's law (``sample_further``), or at the fixed point of a
fit that searched for its prior (``sample_posterior``). So a few reads of the genotypes bring them away from there (``BURN``), and each has a noise variance of its own, drawn given its residual
after every read. A yes/no trait has the metric of its fit, where the noise is 1.

After every read a chain also draws the overall size of its effects (``_factor``), for with few cases the data can hardly tell it. All effects times c and all their variances times c^2 leave the
prior's density of the effects as it was. What changes is the likelihood, a parabola in c, and the prior of the heritability that these variances expect (``prior_average.size_prior``).

A score's interval needs the effects together, linked ones above all, so the draws kept are whole states of the chains."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple, Sequence

import numpy as np

from sv_pgs._typing import F32Array, F64Array, I64Array
from sv_pgs.binary_likelihood import LOGISTIC_VARIANCE
from sv_pgs.effect_law import second_moment
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.piece_chains import SUMS, PieceChains, averaging_bytes, chains_bytes, chains_of
from sv_pgs.piece_sweeps import Part
from sv_pgs.prior_average import expected_heritability, law_heritability, size_prior
from sv_pgs.progress import log
from sv_pgs.scale_mixture import OwnPlaces, prior_second_moment

CHAINS, PASSES, BURN, READS = 32, 10, 2, 8
"""Chains, passes over a piece at each read of the genotypes, the reads before anything is averaged and those after."""

_HALVES = 2
"""The chains add up in two halves: how far these lie apart is the average's error."""


def sampling_bytes(chains: int, members: int, samples: int, nodes: int) -> int:
    """The host's bytes that a model's sampling holds beside its fixed point: the ``chains``, one sum of their signs, and their halves' sums, which at the end stand beside their averages
    and the visits they are divided by. The draws lie in a file."""
    return chains_bytes(chains, members, samples, nodes) + averaging_bytes(_HALVES, members) + np.dtype(np.float64).itemsize * members


def chains_from(main: Any, part: Part, chains: int, groups: int, passes: int, seed: int, kind: type[PieceChains] = PieceChains) -> PieceChains:
    """``chains`` chains of ``part``'s only model on ``main``'s genotypes, with their sums in ``groups`` groups, one after the other."""
    every = np.arange(chains)
    return kind(
        main.gaussian.source, main.ties.group, main.sign, [main.gaussian.adjusted], [chains_of(part, chains)], names=np.column_stack([0 * every, every]),
        sets=every * groups // chains, passes=passes, seed=seed,
    )


def _factor(log_density: Callable[[float], float], random: np.random.Generator) -> float:
    """The log of a factor drawn from ``log_density``, starting at 0 (slice sampling)."""
    level = log_density(0.0) - random.exponential()
    if not np.isfinite(level):
        raise FloatingPointError(f"the overall size of the effects has a log density of {level} where its chain stands.")
    low = -random.random()
    high = low + 1.0
    while log_density(low) > level:
        low -= 1.0
    while log_density(high) > level:
        high += 1.0
    while True:
        drawn = random.uniform(low, high)
        # 0 itself always counts, so this ends where only rounding tells the density there from the level.
        if log_density(drawn) >= level:
            return drawn
        low, high = (drawn, high) if drawn < 0.0 else (low, drawn)


def rescaled(
    moving: PieceChains, targets: Sequence[Any], whole: float, noise: F64Array, beside: F64Array, priors: Sequence[Callable[[float], float]], random: np.random.Generator,
) -> None:
    """A new overall size of every chain's effects given all else. ``targets``: the model's target as ``moving`` takes it, ``whole`` its square. ``beside``: the variances that the
    heritability is held against. ``priors``: each chain's of its size (``size_prior``)."""
    left, both = moving.measured(targets)
    scores, products = whole - 2.0 * both + left, whole - both

    def density(chain: int) -> Callable[[float], float]:
        def at(log_factor: float) -> float:
            # The likelihood less that of the size as it is: with little noise both are so high that their difference would be lost in their last digits.
            grown = np.expm1(log_factor)
            return grown * (products[chain] - (1.0 + 0.5 * grown) * scores[chain]) / noise[chain] + priors[chain](moving.sizes[chain] + 2.0 * log_factor - np.log(beside[chain]))

        return at

    moving.resize(np.exp([_factor(density(chain), random) for chain in range(noise.size)]), targets)


@dataclass(frozen=True)
class Posterior:
    """A model's posterior: its effects' ``mean``, ``variance``, how often each was ``positive`` and its variance under the learned prior [members], ``draws`` of all of them together
    [members, K], the average ``noise`` variance, and the ``error`` of a sampled mean: how far its chains' halves lie apart, as a share of the score's variance (NaN: not sampled)."""

    mean: F64Array
    variance: F64Array
    positive: F64Array
    prior_variance: F64Array
    draws: F32Array
    noise: float
    error: float


def sample_posterior(main: Any, model: int, hyperparameters: Any, draws: F32Array, seed: int, own: OwnPlaces | None = None) -> Posterior:
    """The posterior of ``model`` at ``hyperparameters`` with any overall size, from its fixed point in ``main``. ``draws`` [members, K] takes its draws. ``own``: the trait's own records where
    ``main``'s are a group's."""
    part, broker = main._part({model: hyperparameters}), current_broker()
    prior, expected = size_prior(expected_heritability(main.prior, hyperparameters.coefficients, own)), prior_second_moment(main.prior, hyperparameters)[None]
    nbytes = sampling_bytes(CHAINS, draws.shape[0], main.sample_count, part.grid.shape[-1])
    with broker.reserve(HOST, nbytes, "a posterior's chains") if broker is not None else nullcontext():
        targets = [np.asarray(main.projected_targets[model], dtype=np.float64)]
        # The chains are most of what this holds, and they go with the walk.
        noise = np.full(CHAINS, float(main.noise[model]))
        walk = _walked(main, model, chains_from(main, part, CHAINS, _HALVES, PASSES, seed), targets, [prior] * CHAINS, noise, draws, seed, BURN)
        return _ended(main, model, walk, expected, draws)


def sample_further(starts: Any, draws: F32Array, seed: int, burn: int = BURN) -> Posterior:
    """The posterior of a measured trait under the laws that the chains of ``starts`` hold (``law_learning.Starts``), each law with the same number of chains and with any overall size. They go on from
    where those stand, and their first ``burn`` reads don't count. ``draws`` as in ``sample_posterior``."""
    trait, count, broker = starts.trait, len(starts.laws), current_broker()
    main, nbytes = trait.main, sampling_bytes(CHAINS, draws.shape[0], trait.main.sample_count, starts.laws[0].log_weight.size)
    priors = [size_prior(law_heritability(law, trait.own)) for law in starts.laws]
    expected = np.stack([np.where(trait.own, second_moment(law) / trait.left, 0.0) for law in starts.laws])
    with broker.reserve(HOST, nbytes, "a posterior's chains") if broker is not None else nullcontext():
        targets, of_law = [np.asarray(main.projected_targets[0], dtype=np.float64)] * count, np.repeat(np.arange(count), CHAINS // count)
        walk = _walked(main, 0, starts.copied(CHAINS, PASSES), targets, [priors[law] for law in of_law], starts.noise[of_law], draws, seed, burn)
        return _ended(main, 0, walk, expected, draws)


class _Walk(NamedTuple):
    """What the chains leave: their sums' ``averages`` [halves, sums, members], how often each effect was ``above`` 0, and at every read that counts each chain's ``noises`` and ``sizes``."""

    averages: F64Array
    above: I64Array
    noises: F64Array
    sizes: F64Array


def _walked(
    main: Any, model: int, moving: PieceChains, targets: Sequence[Any], priors: Sequence[Callable[[float], float]], noise: F64Array, draws: F32Array, seed: int, burn: int,
) -> _Walk:
    """All reads of the ``moving`` chains, which leave their states in ``draws``. ``targets``: the model's target as they take it. ``priors`` and ``noise``: each chain's prior of its size, and its
    noise variance at first. The first ``burn`` reads don't count."""
    random, chains, degrees = np.random.default_rng([seed, model]), moving.model_count, float(main.residual_dimension[model])
    draw_count, noises, sizes, above = draws.shape[1], [], [], np.zeros(len(draws), dtype=np.int64)
    whole, measured = float(np.sum(np.square(main.projected_targets[model], dtype=np.float64))), main.sites[model] is None
    states = -(-draw_count // chains)
    # The states kept lie evenly over the reads that count, the last one among them.
    keeping = {burn + READS * (number + 1) // states - 1: number for number in range(states)}
    for read in range(burn + READS):
        if read == burn:
            moving.restart()
        moving.read(noise)
        rescaled(moving, targets, whole, noise, noise if measured else np.full(chains, LOGISTIC_VARIANCE), priors, random)
        if measured:
            # Drawn given the residual alone, and kept as often as the prior of the size allows, which is held against the noise.
            drawn = moving.measured(targets)[0] / random.chisquare(degrees, size=chains)
            gain = [prior(size - np.log(new)) - prior(size - np.log(old)) for prior, size, new, old in zip(priors, moving.sizes, drawn, noise)]
            noise = np.where(np.log(random.random(chains)) < gain, drawn, noise)
        if read >= burn:
            noises.append(noise)
            sizes.append(moving.sizes.copy())
            above += moving.above()
        if (number := keeping.get(read)) is not None:
            first = number * chains
            draws[:, first : first + chains] = moving.states()[: draw_count - first].T
    return _Walk(moving.averages(), above, np.array(noises), np.array(sizes))


def _ended(main: Any, model: int, walk: _Walk, expected: F64Array, draws: F32Array) -> Posterior:
    """The posterior that the chains' ``walk`` found. ``expected`` [laws, members]: each effect's variance at a size of 0 under each law that as many of the chains had, one after the other."""
    averages, noises, sizes, chains = walk.averages, walk.noises, walk.sizes, walk.sizes.shape[1]
    halves, square, variance = averages[:, SUMS.index("mean")], *(averages[:, SUMS.index(name)].mean(axis=0) for name in ("square of the mean", "variance"))
    mean, apart = halves.mean(axis=0), 0.5 * (halves[0] - halves[1])
    spread, positive = variance + np.maximum(square - np.square(mean), 0.0), walk.above / (READS * chains)
    wrong, whole = (float(np.sum(np.square(main._image(values, model)))) for values in (apart[:, None], mean[:, None]))
    error = wrong / whole if whole else 0.0
    log(
        f"posterior: model {model}: {chains} chains, {READS} reads of {PASSES} passes that count; noise {np.mean(noises):.6g} from {float(main.noise[model]):.6g} at first; "
        f"variances times {np.exp(np.mean(sizes)):.3g}, {np.std(sizes):.2g} either way in the log; "
        f"the chains' error is {error:.3g} of the score's variance"
    )
    of_law = np.exp(sizes).mean(axis=0).reshape(len(expected), -1).mean(axis=1)
    return Posterior(
        mean=mean, variance=spread, positive=positive, prior_variance=of_law @ expected / len(expected), draws=draws, noise=float(np.mean(noises)),
        error=error,
    )
