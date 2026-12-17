"""A trait's posterior given the shape of its learned prior, by sampling: the average of its effects and states of its chains.

Between linked records the posterior has many far modes, and any solution of a mean-field ascent is one of them. A Gibbs chain (``piece_chains``) goes from one to the next. What is averaged are the
means that each effect has given the others, which vary less than the effects drawn. The chains start at the fit's fixed point, so a few reads of the genotypes bring them away from it (``BURN``),
and each has a noise variance of its own, drawn given its residual after every read. A yes/no trait has the metric of its fit, where the noise is 1.

After every read a chain also draws the overall size of its effects (``_factor``), for with few cases the data can hardly tell it. All effects times c and all their variances times c^2 leave the
prior's density of the effects as it was. What changes is the likelihood, a parabola in c, and the prior of the heritability that these variances expect (``prior_average.size_prior``).

A score's interval needs the effects together, linked ones above all, so the draws kept are whole states of the chains."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable
from zlib import crc32

import numpy as np

from sv_pgs._typing import F32Array, F64Array
from sv_pgs.binary_likelihood import LOGISTIC_VARIANCE
from sv_pgs.dual_solve import BlockWork
from sv_pgs.memory_broker import HOST, current_broker, to_host
from sv_pgs.piece_chains import SUMS, PieceChains, chain_bytes, chains_of
from sv_pgs.piece_sweeps import Part, PieceSweeps
from sv_pgs.prior_average import size_prior
from sv_pgs.progress import log
from sv_pgs.scale_mixture import OwnPlaces

CHAINS, PASSES, BURN, READS = 32, 10, 2, 8
"""Chains, passes over a piece at each read of the genotypes, the reads before anything is averaged and those after."""

_HALVES = 2
"""The chains add up in two halves: how far these lie apart is the average's error."""


def sampling_bytes(members: int, samples: int, nodes: int) -> int:
    """The host's bytes that a model's sampling holds beside its fixed point: the chains, their halves' sums and one of their signs. The draws lie in a file."""
    return CHAINS * chain_bytes(members, samples, nodes) + np.dtype(np.float64).itemsize * (_HALVES * len(SUMS) + 1) * members


def own_number(main: Any, model: int) -> int:
    """The number that a trait's chains draw by, from its people's outcomes: the same whichever traits are fitted beside it."""
    sites = main.sites[model]
    outcomes = to_host(main.gaussian.targets)[:, model] if sites is None else sites.labels
    return crc32(np.asarray(outcomes, dtype=np.float64)[main.root[:, model] > 0.0].tobytes()) >> 1


def chains_from(main: Any, part: Part, chains: int, groups: int, passes: int, seed: int, number: int = 0, kind: type[PieceChains] = PieceChains) -> PieceChains:
    """``chains`` chains of ``part``'s only model on ``main``'s genotypes, with their sums in ``groups`` groups, one after the other. ``number``: the trait's (``own_number``)."""
    every = np.arange(chains)
    return kind(
        main.gaussian.source, main.ties.group, main.sign, main.gaussian.adjusted.values, [chains_of(part, chains)], names=np.column_stack([np.full(chains, number), every]),
        sets=every * groups // chains, passes=passes, seed=seed,
    )


def one_read(source: Any, wanted: list[tuple[PieceSweeps, np.ndarray]]) -> BlockWork:
    """A sweep of each of ``wanted`` at its noise, all in one read of the genotypes."""
    for sweeps, noise in wanted:
        sweeps.begin(noise)

    def block(start: int, _stop: int, tile: Any, _shared: dict, _rows: dict) -> None:
        for sweeps, _noise in wanted:
            sweeps.step(start, tile)

    return BlockWork(block=block, answers=lambda: [sweeps.end() for sweeps, _noise in wanted], in_order=True)


def _factor(log_density: Callable[[float], float], random: np.random.Generator) -> float:
    """The log of a factor drawn from ``log_density``, starting at 0 (slice sampling)."""
    level = log_density(0.0) - random.exponential()
    low = -random.random()
    high = low + 1.0
    while log_density(low) > level:
        low -= 1.0
    while log_density(high) > level:
        high += 1.0
    while True:
        drawn = random.uniform(low, high)
        if log_density(drawn) > level:
            return drawn
        low, high = (drawn, high) if drawn < 0.0 else (low, drawn)


def rescaled(moving: PieceChains, target: F64Array, noise: F64Array, beside: F64Array, prior: Callable[[float], float], random: np.random.Generator) -> None:
    """A new overall size of every chain's effects given all else. ``beside``: the variances that the heritability is held against."""
    left, both = moving.measured([target])
    whole = float(target @ target)
    scores, products = whole - 2.0 * both + left, whole - both

    def density(chain: int) -> Callable[[float], float]:
        def at(log_factor: float) -> float:
            factor = np.exp(log_factor)
            return factor * (products[chain] - 0.5 * factor * scores[chain]) / noise[chain] + prior(moving.sizes[chain] + 2.0 * log_factor - np.log(beside[chain]))

        return at

    moving.resize(np.exp([_factor(density(chain), random) for chain in range(noise.size)]), [target])


@dataclass(frozen=True)
class Posterior:
    """A model's posterior: its effects' ``mean``, ``variance`` and how often each was ``positive`` [members], ``draws`` of all of them together [members, K], and the average ``noise`` variance."""

    mean: F64Array
    variance: F64Array
    positive: F64Array
    draws: F32Array
    noise: float


def sample_posterior(main: Any, model: int, hyperparameters: Any, draws: F32Array, seed: int, own: OwnPlaces | None = None) -> Posterior:
    """The posterior of ``model`` at ``hyperparameters`` with any overall size, from its fixed point in ``main``. ``draws`` [members, K] takes its draws. ``own``: the trait's own records where
    ``main``'s are a group's."""
    part, broker = main._part({model: hyperparameters}), current_broker()
    nbytes = sampling_bytes(draws.shape[0], main.sample_count, part.grid.shape[-1])
    with broker.reserve(HOST, nbytes, "a posterior's chains") if broker is not None else nullcontext():
        return _sampled(main, model, part, size_prior(main.prior, hyperparameters.coefficients, own), draws, seed)


def _sampled(main: Any, model: int, part: Part, prior: Callable[[float], float], draws: F32Array, seed: int) -> Posterior:
    number = own_number(main, model)
    source, moving = main.gaussian.source, chains_from(main, part, CHAINS, _HALVES, PASSES, seed, number)
    random, noise, degrees = np.random.default_rng([seed, number]), np.full(CHAINS, float(main.noise[model])), float(main.residual_dimension[model])
    draw_count, noises, sizes, above = draws.shape[1], [], [], np.zeros(len(draws), dtype=np.int64)
    target, measured = np.asarray(main.projected_targets[model], dtype=np.float64), main.sites[model] is None
    states = -(-draw_count // CHAINS)
    # The states kept lie evenly over the reads that count, the last one among them.
    keeping = {BURN + READS * (state + 1) // states - 1: state for state in range(states)}
    for read in range(BURN + READS):
        if read == BURN:
            moving.restart()
        source.together(one_read, (moving, noise))
        rescaled(moving, target, noise, noise if measured else np.full(CHAINS, LOGISTIC_VARIANCE), prior, random)
        if measured:
            # Drawn given the residual alone, and kept as often as the prior of the size allows, which is held against the noise.
            drawn = moving.measured([target])[0] / random.chisquare(degrees, size=CHAINS)
            gain = [prior(size - np.log(new)) - prior(size - np.log(old)) for size, new, old in zip(moving.sizes, drawn, noise)]
            noise = np.where(np.log(random.random(CHAINS)) < gain, drawn, noise)
        if read >= BURN:
            noises.append(noise)
            sizes.append(moving.sizes.copy())
            above += np.count_nonzero(moving.effect > 0.0, axis=0)
        if (state := keeping.get(read)) is not None:
            first = state * CHAINS
            draws[:, first : first + CHAINS] = moving.effect[: draw_count - first].T
    averages = moving.averages()
    halves, square, variance = averages[:, SUMS.index("mean")], *(averages[:, SUMS.index(name)].mean(axis=0) for name in ("square of the mean", "variance"))
    mean, apart = halves.mean(axis=0), 0.5 * (halves[0] - halves[1])
    spread, positive = variance + np.maximum(square - np.square(mean), 0.0), above / (READS * CHAINS)
    wrong, whole = (float(np.sum(np.square(main._image(values, model)))) for values in (apart[:, None], mean[:, None]))
    log(
        f"posterior: model {model}: {CHAINS} chains, {BURN} + {READS} reads of {PASSES} passes; noise {np.mean(noises):.6g} from {float(main.noise[model]):.6g} at the fixed point; "
        f"variances times {np.exp(np.mean(sizes)):.3g}, {np.std(sizes):.2g} either way in the log; "
        f"the chains' error is {wrong / whole if whole else 0.0:.3g} of the score's variance"
    )
    return Posterior(mean=mean, variance=spread, positive=positive, draws=draws, noise=float(np.mean(noises)))
