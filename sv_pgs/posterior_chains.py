"""A trait's posterior given the shape of its learned prior, by sampling: the average of its effects and states of its chains.

Between linked records the posterior has many far modes, and any solution of a mean-field ascent is one of them. A Gibbs chain (``piece_chains``) goes from one to the next. What is averaged are the
means that each effect has given the others, which vary less than the effects drawn. The chains start at the fit's fixed point, so a few reads of the genotypes bring them away from it (``BURN``),
and each has a noise variance of its own, drawn given its residual after every read. A yes/no trait has the metric of its fit, where the noise is 1.

After every read a chain also draws the overall size of its effects (``_factor``), for with few cases the data can hardly tell it. All effects times c and all their variances times c^2 leave the
prior's density of the effects as it was. What changes is the likelihood, a parabola in c, and the prior of the heritability that these variances expect (``prior_average.size_prior``).

A score's interval needs the effects together, linked ones above all, so the draws kept are whole states of the chains.

Where cards hold the genotypes, the chains are there too (``card_sampler``), and only their averages, their states and the sizes of their residuals come here. On several cards all run
this file's loop side by side, each for its own people and with the same random numbers."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import numpy as np

from sv_pgs._typing import F32Array, F64Array, I64Array
from sv_pgs.binary_likelihood import LOGISTIC_VARIANCE
from sv_pgs.card_genotypes import People
from sv_pgs.card_sampler import CardSampler, LaidOut, Prior
from sv_pgs.card_shares import Share
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.piece_chains import SUMS, PieceChains, chain_bytes, chains_of
from sv_pgs.piece_sweeps import Part
from sv_pgs.prior_average import size_prior
from sv_pgs.progress import log
from sv_pgs.scale_mixture import OwnPlaces, class_log_density, log_scale

CHAINS, PASSES, BURN, READS = 32, 10, 2, 8
"""Chains, passes over a piece at each read of the genotypes, the reads before anything is averaged and those after."""

_HALVES = 2
"""The chains add up in two halves: how far these lie apart is the average's error."""


def sampling_bytes(members: int, samples: int, nodes: int) -> int:
    """The host's bytes that a model's sampling holds beside its fixed point: the chains, their halves' sums and one of their signs. The draws lie in a file."""
    return CHAINS * chain_bytes(members, samples, nodes) + np.dtype(np.float64).itemsize * (_HALVES * len(SUMS) + 1) * members


def chains_from(main: Any, part: Part, chains: int, groups: int, passes: int, seed: int, kind: type[PieceChains] = PieceChains) -> PieceChains:
    """``chains`` chains of ``part``'s only model on ``main``'s genotypes, with their sums in ``groups`` groups, one after the other."""
    every = np.arange(chains)
    return kind(
        main.gaussian.source, main.ties.group, main.sign, [main.gaussian.adjusted], [chains_of(part, chains)], names=np.column_stack([0 * every, every]),
        sets=every * groups // chains, passes=passes, seed=seed,
    )


def _on_card(main: Any, laid: LaidOut, share: Share, model: int, hyperparameters: Any, seed: int) -> tuple[CardSampler, Any]:
    """The chains of ``model`` from where it stands in ``main``, on the current card, which has this ``share`` of the people, and there its target [1, person], both in units of
    r = W (z - X m - C g)."""
    cupy, prior, every, root, (covariates, layouts) = main.gaussian.array_module, main.prior, np.arange(CHAINS), main.root[:, model], laid.on_card[share.number]
    weights, residual, target = share.placed(cupy, np.stack([main.weights[:, model], root * main.residual[model], root * main.projected_targets[model]]))[:, None]
    single = lambda values: cupy.asarray(values, dtype=np.float32)
    law = Prior(
        single(main.member_squares[:, [model]]), single(log_scale(prior, hyperparameters.coefficients)[:, None]), cupy.asarray(main.class_index, dtype=np.int32),
        single(np.exp(class_log_density(prior, hyperparameters.coefficients))[None]), single(np.exp(prior.log_variance_grid)[None]),
    )
    state = People(cupy, [covariates], weights, cupy.repeat(residual, CHAINS, axis=0), 0 * every, share)
    return CardSampler(
        cupy, layouts, state, law, cupy.repeat(single(main.mean[:, [model]]), CHAINS, axis=1), names=np.column_stack([0 * every, every]),
        sets=every * _HALVES // CHAINS, passes=PASSES, seed=seed,
    ), target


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


def rescaled(
    moving: PieceChains | CardSampler, targets: Any, whole: float, noise: F64Array, beside: F64Array, prior: Callable[[float], float], random: np.random.Generator,
) -> None:
    """A new overall size of every chain's effects given all else. ``whole``: the square of the target, which ``targets`` holds as the chains take it. ``beside``: the variances
    that the heritability is held against."""
    left, both = moving.measured(targets)
    scores, products = whole - 2.0 * both + left, whole - both

    def density(chain: int) -> Callable[[float], float]:
        def at(log_factor: float) -> float:
            factor = np.exp(log_factor)
            return factor * (products[chain] - 0.5 * factor * scores[chain]) / noise[chain] + prior(moving.sizes[chain] + 2.0 * log_factor - np.log(beside[chain]))

        return at

    moving.resize(np.exp([_factor(density(chain), random) for chain in range(noise.size)]), targets)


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
    broker, prior = current_broker(), size_prior(main.prior, hyperparameters.coefficients, own)
    if main.gaussian.array_module is not np:
        with main.gaussian.source.turn(on_card=True):
            laid = main.laid_out(CHAINS)
            found = laid.shares.run(lambda share: _moved(main, model, *_on_card(main, laid, share, model, hyperparameters, seed), prior, draws, seed, keeps=share.number == 0))
        return _posterior(main, model, found[0]._replace(averages=laid.together([reads.averages for reads in found])), draws)
    part = main._part({model: hyperparameters})
    nbytes = sampling_bytes(draws.shape[0], main.sample_count, part.grid.shape[-1])
    with broker.reserve(HOST, nbytes, "a posterior's chains") if broker is not None else nullcontext():
        moving = chains_from(main, part, CHAINS, _HALVES, PASSES, seed)
        return _posterior(main, model, _moved(main, model, moving, [main.projected_targets[model]], prior, draws, seed), draws)


class _Reads(NamedTuple):
    """What the reads that count leave: the chains' ``averages`` [half, ``SUMS``, members], how many draws of each effect were ``above`` 0, and at every read each chain's ``noises`` and the
    ``sizes`` of its effects."""

    averages: F64Array
    above: I64Array
    noises: list[F64Array]
    sizes: list[F64Array]


def _moved(
    main: Any, model: int, moving: PieceChains | CardSampler, targets: Any, prior: Callable[[float], float], draws: F32Array, seed: int, keeps: bool = True,
) -> _Reads:
    """The ``moving`` chains' reads. ``targets``: the model's target as they take it. ``draws`` takes their states where it ``keeps`` them: of cards side by side only one does."""
    random, noise, degrees = np.random.default_rng([seed, model]), np.full(CHAINS, float(main.noise[model])), float(main.residual_dimension[model])
    draw_count, noises, sizes, above = draws.shape[1], [], [], np.zeros(len(draws), dtype=np.int64)
    whole, measured = float(np.sum(np.square(main.projected_targets[model]))), main.sites[model] is None
    states = -(-draw_count // CHAINS)
    # The states kept lie evenly over the reads that count, the last one among them.
    keeping = {BURN + READS * (number + 1) // states - 1: number for number in range(states)}
    for read in range(BURN + READS):
        if read == BURN:
            moving.restart()
        moving.read(noise)
        rescaled(moving, targets, whole, noise, noise if measured else np.full(CHAINS, LOGISTIC_VARIANCE), prior, random)
        if measured:
            # Drawn given the residual alone, and kept as often as the prior of the size allows, which is held against the noise.
            drawn = moving.measured(targets)[0] / random.chisquare(degrees, size=CHAINS)
            gain = [prior(size - np.log(new)) - prior(size - np.log(old)) for size, new, old in zip(moving.sizes, drawn, noise)]
            noise = np.where(np.log(random.random(CHAINS)) < gain, drawn, noise)
        if read >= BURN:
            noises.append(noise)
            sizes.append(moving.sizes.copy())
            above += moving.above()
        if keeps and (number := keeping.get(read)) is not None:
            first = number * CHAINS
            draws[:, first : first + CHAINS] = moving.states()[: draw_count - first].T
    return _Reads(np.asarray(moving.averages(), dtype=np.float64), above, noises, sizes)


def _posterior(main: Any, model: int, reads: _Reads, draws: F32Array) -> Posterior:
    averages, above, noises, sizes = reads
    halves, square, variance = averages[:, SUMS.index("mean")], *(averages[:, SUMS.index(name)].mean(axis=0) for name in ("square of the mean", "variance"))
    mean, apart = halves.mean(axis=0), 0.5 * (halves[0] - halves[1])
    spread, positive = variance + np.maximum(square - np.square(mean), 0.0), above / (READS * CHAINS)
    wrong, score = (float(np.sum(np.square(main._image(values, model)))) for values in (apart[:, None], mean[:, None]))
    log(
        f"posterior: model {model}: {CHAINS} chains, {BURN} + {READS} reads of {PASSES} passes; noise {np.mean(noises):.6g} from {float(main.noise[model]):.6g} at the fixed point; "
        f"variances times {np.exp(np.mean(sizes)):.3g}, {np.std(sizes):.2g} either way in the log; "
        f"the chains' error is {wrong / score if score else 0.0:.3g} of the score's variance"
    )
    return Posterior(mean=mean, variance=spread, positive=positive, draws=draws, noise=float(np.mean(noises)))
