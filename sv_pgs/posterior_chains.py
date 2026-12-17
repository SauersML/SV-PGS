"""A trait's posterior given the shape of its learned prior, by sampling: the average of its effects and states of its chains.

Between linked records the posterior has many far modes, and any solution of a mean-field ascent is one of them. A Gibbs chain (``piece_chains``) goes from one to the next. What is averaged are the
means that each effect has given the others, which vary less than the effects drawn. The chains start at the fit's fixed point, so a few reads of the genotypes bring them away from it (``BURN``),
and each has a noise variance of its own, drawn given its residual after every read. A yes/no trait has the metric of its fit, where the noise is 1.

After every read a chain also draws the overall size of its effects (``_factor``), for with few cases the data can hardly tell it. All effects times c and all their variances times c^2 leave the
prior's density of the effects as it was. What changes is the likelihood, a parabola in c, and the prior of the heritability that these variances expect (``prior_average.size_prior``).

A score's interval needs the effects together, linked ones above all, so the draws kept are whole states of the chains."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Callable, NamedTuple, Sequence

import numpy as np

from sv_pgs._typing import F32Array, F64Array, I64Array
from sv_pgs.binary_likelihood import LOGISTIC_VARIANCE
from sv_pgs.fit_journal import Apart, arrived, once, pause
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.piece_chains import SUMS, PieceChains, averaging_bytes, chains_bytes, chains_of
from sv_pgs.piece_sweeps import Part
from sv_pgs.prior_average import size_prior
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
    moving: PieceChains, targets: Sequence[Any], whole: float, noise: F64Array, beside: F64Array, prior: Callable[[float], float], random: np.random.Generator,
) -> None:
    """A new overall size of every chain's effects given all else. ``targets``: the model's target as ``moving`` takes it, ``whole`` its square. ``beside``: the variances that the
    heritability is held against."""
    left, both = moving.measured(targets)
    scores, products = whole - 2.0 * both + left, whole - both

    def density(chain: int) -> Callable[[float], float]:
        def at(log_factor: float) -> float:
            # The likelihood less that of the size as it is: with little noise both are so high that their difference would be lost in their last digits.
            grown = np.expm1(log_factor)
            return grown * (products[chain] - (1.0 + 0.5 * grown) * scores[chain]) / noise[chain] + prior(moving.sizes[chain] + 2.0 * log_factor - np.log(beside[chain]))

        return at

    moving.resize(np.exp([_factor(density(chain), random) for chain in range(noise.size)]), targets)


@dataclass(frozen=True)
class Posterior(Apart):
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
    sampling = _Sampling(main, model, draws, seed)
    posterior = once("posterior", lambda: sampling.posterior(hyperparameters, own), owner=sampling, keeps=True)
    if posterior.draws is draws:
        return posterior
    draws[:] = posterior.draws  # which a stopped fit's journal gave back in memory
    return replace(posterior, draws=draws)


class _Walk(NamedTuple):
    """What the chains leave: their sums' ``averages`` [halves, sums, members], how often each effect was ``above`` 0, and at every read that counts each chain's ``noises`` and ``sizes``."""

    averages: F64Array
    above: I64Array
    noises: F64Array
    sizes: F64Array


class _Sampling:
    """The chains of ``model``, which leave their states in ``draws``. In a fit that was stopped between two of their reads they go on from there, to the bit (``fit_journal``)."""

    def __init__(self, main: Any, model: int, draws: F32Array, seed: int) -> None:
        self._main, self._model, self._draws, self._seed = main, model, draws, seed
        self._moving: PieceChains | None = None
        self._random, self._noise = np.random.default_rng([seed, model]), np.full(CHAINS, float(main.noise[model]))
        self._noises: list[F64Array] = []
        self._sizes: list[F64Array] = []
        self._above, self._drawn = np.zeros(len(draws), dtype=np.int64), 0

    def posterior(self, hyperparameters: Any, own: OwnPlaces | None) -> Posterior:
        main, model, draws = self._main, self._model, self._draws
        part, broker = main._part({model: hyperparameters}), current_broker()
        prior, expected = size_prior(main.prior, hyperparameters.coefficients, own), prior_second_moment(main.prior, hyperparameters)
        nbytes = sampling_bytes(CHAINS, draws.shape[0], main.sample_count, part.grid.shape[-1])
        with broker.reserve(HOST, nbytes, "a posterior's chains") if broker is not None else nullcontext():
            targets = [np.asarray(main.projected_targets[model], dtype=np.float64)]
            self._moving = chains_from(main, part, CHAINS, _HALVES, PASSES, self._seed)
            self._walk(self._moving, targets, prior)
            # The chains are most of what this holds, and they go with the walk.
            averages, self._moving = self._moving.averages(), None
            return _ended(main, model, _Walk(averages, self._above, np.array(self._noises), np.array(self._sizes)), expected, draws)

    def _walk(self, moving: PieceChains, targets: Sequence[Any], prior: Callable[[float], float]) -> None:
        """All reads of the ``moving`` chains. ``targets``: the model's target as they take it."""
        main, model, draws, random = self._main, self._model, self._draws, self._random
        draw_count, degrees = draws.shape[1], float(main.residual_dimension[model])
        whole, measured = float(np.sum(np.square(main.projected_targets[model], dtype=np.float64))), main.sites[model] is None
        states = -(-draw_count // CHAINS)
        # The states kept lie evenly over the reads that count, the last one among them.
        keeping = {BURN + READS * (number + 1) // states - 1: number for number in range(states)}

        def turn(read: int) -> None:
            if read == BURN:
                moving.restart()
            moving.read(self._noise)
            rescaled(moving, targets, whole, self._noise, self._noise if measured else np.full(CHAINS, LOGISTIC_VARIANCE), prior, random)
            if measured:
                # Drawn given the residual alone, and kept as often as the prior of the size allows, which is held against the noise.
                drawn = moving.measured(targets)[0] / random.chisquare(degrees, size=CHAINS)
                gain = [prior(size - np.log(new)) - prior(size - np.log(old)) for size, new, old in zip(moving.sizes, drawn, self._noise)]
                self._noise = np.where(np.log(random.random(CHAINS)) < gain, drawn, self._noise)
            if read >= BURN:
                self._noises.append(self._noise)
                self._sizes.append(moving.sizes.copy())
                self._above += moving.above()
            if (number := keeping.get(read)) is not None:
                first = number * CHAINS
                draws[:, first : first + CHAINS] = moving.states()[: draw_count - first].T
                self._drawn = first + CHAINS

        for read in range(BURN + READS):
            self._go_on(moving, arrived())
            pause()
            once("read", partial(turn, read), whole=True)

    def _go_on(self, moving: PieceChains, standing: dict[str, Any] | None) -> None:
        """From ``standing``, a ``journal_running``, of which nothing is kept: together it is as large as the chains."""
        if standing is None:
            return
        moving.go_on(**standing["chains"])
        self._random.bit_generator.state = standing["random"]
        self._noise, self._noises, self._sizes = np.array(standing["noise"]), list(np.array(standing["noises"])), list(np.array(standing["sizes"]))
        self._above[:], self._drawn = standing["above"], standing["draws"].shape[1]
        self._draws[:, : self._drawn] = standing["draws"]

    def journal_state(self) -> None:
        """The posterior is all that the chains leave."""

    def journal_take(self, _state: None) -> None:
        """Nothing of the chains is asked for again."""

    def journal_running(self) -> dict[str, Any] | None:
        return None if self._moving is None else {
            "chains": self._moving.held(), "random": self._random.bit_generator.state, "noise": self._noise, "noises": self._noises, "sizes": self._sizes, "above": self._above,
            "draws": self._draws[:, : self._drawn],
        }


def _ended(main: Any, model: int, walk: _Walk, expected: F64Array, draws: F32Array) -> Posterior:
    """The posterior that the chains' ``walk`` found. ``expected``: each effect's variance under the prior at a size of 0."""
    averages, noises, sizes = walk.averages, walk.noises, walk.sizes
    halves, square, variance = averages[:, SUMS.index("mean")], *(averages[:, SUMS.index(name)].mean(axis=0) for name in ("square of the mean", "variance"))
    mean, apart = halves.mean(axis=0), 0.5 * (halves[0] - halves[1])
    spread, positive = variance + np.maximum(square - np.square(mean), 0.0), walk.above / (READS * CHAINS)
    wrong, whole = (float(np.sum(np.square(main._image(values, model)))) for values in (apart[:, None], mean[:, None]))
    error = wrong / whole if whole else 0.0
    log(
        f"posterior: model {model}: {CHAINS} chains, {BURN} + {READS} reads of {PASSES} passes; noise {np.mean(noises):.6g} from {float(main.noise[model]):.6g} at the fixed point; "
        f"variances times {np.exp(np.mean(sizes)):.3g}, {np.std(sizes):.2g} either way in the log; "
        f"the chains' error is {error:.3g} of the score's variance"
    )
    return Posterior(
        mean=mean, variance=spread, positive=positive, prior_variance=expected * float(np.mean(np.exp(sizes))), draws=draws, noise=float(np.mean(noises)),
        error=error,
    )
