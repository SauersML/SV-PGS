"""A measured trait's posterior given its learned prior, by sampling: the average of its effects and states of its chains.

Between linked records the posterior has many far modes, and any solution of a mean-field ascent is one of them. A Gibbs chain (``piece_chains``) goes from one to the next. What is averaged are the
means that each effect has given the others, which vary less than the effects drawn. The chains start at the fit's fixed point, so a few reads of the genotypes bring them away from it (``BURN``),
and each has a noise variance of its own, drawn given its residual after every read.

A score's interval needs the effects together, linked ones above all, so the draws kept are whole states of the chains."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np

from sv_pgs._typing import F32Array, F64Array
from sv_pgs.dual_solve import BlockWork
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.piece_chains import SUMS, PieceChains, chain_bytes, chains_of, explained_bytes
from sv_pgs.piece_sweeps import Part, PieceSweeps
from sv_pgs.progress import log

CHAINS, PASSES, BURN, READS = 32, 10, 2, 8
"""Chains, passes over a piece at each read of the genotypes, the reads before anything is averaged and those after."""

_HALVES = 2
"""The chains add up in two halves: how far these lie apart is the average's error."""


def sampling_bytes(members: int, samples: int, covariates: int, nodes: int) -> int:
    """The host's bytes that a model's sampling holds beside its fixed point: the chains, their halves' sums and one of their signs. The draws lie in a file."""
    of_chains = CHAINS * chain_bytes(members, samples, nodes) + explained_bytes(members, samples, covariates)
    return of_chains + np.dtype(np.float64).itemsize * (_HALVES * len(SUMS) + 1) * members


def chains_from(main: Any, part: Part, chains: int, groups: int, passes: int, seed: int, kind: type[PieceChains] = PieceChains) -> PieceChains:
    """``chains`` chains of ``part``'s only model on ``main``'s genotypes, with their sums in ``groups`` groups, one after the other."""
    every = np.arange(chains)
    return kind(
        main.gaussian.source, main.ties.group, main.sign, main.gaussian.adjusted.values, [chains_of(part, chains)], names=np.column_stack([0 * every, every]),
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


@dataclass(frozen=True)
class Posterior:
    """A model's posterior: its effects' ``mean``, ``variance`` and how often each was ``positive`` [members], ``draws`` of all of them together [members, K], and the average ``noise`` variance."""

    mean: F64Array
    variance: F64Array
    positive: F64Array
    draws: F32Array
    noise: float


def sample_posterior(main: Any, model: int, hyperparameters: Any, draws: F32Array, seed: int) -> Posterior:
    """The posterior of ``model`` at ``hyperparameters``, from its fixed point in ``main``. ``draws`` [members, K] takes its draws."""
    part, broker = main._part({model: hyperparameters}), current_broker()
    nbytes = sampling_bytes(draws.shape[0], main.sample_count, part.columns[0].shape[0], part.grid.shape[-1])
    with broker.reserve(HOST, nbytes, "a posterior's chains") if broker is not None else nullcontext():
        return _sampled(main, model, part, draws, seed)


def _sampled(main: Any, model: int, part: Part, draws: F32Array, seed: int) -> Posterior:
    source, members, moving = main.gaussian.source, main.pieces.members, chains_from(main, part, CHAINS, _HALVES, PASSES, seed)
    random, noise, degrees = np.random.default_rng([seed, model]), np.full(CHAINS, float(main.noise[model])), float(main.residual_dimension[model])
    draw_count, noises, above = draws.shape[1], [], np.zeros(members.size, dtype=np.int64)
    states = -(-draw_count // CHAINS)
    # The states kept lie evenly over the reads that count, the last one among them.
    keeping = {BURN + READS * (number + 1) // states - 1: number for number in range(states)}
    for read in range(BURN + READS):
        if read == BURN:
            moving.restart()
        residuals = source.together(one_read, (moving, noise))
        noise = np.square(residuals).sum(axis=1) / random.chisquare(degrees, size=CHAINS)
        if read >= BURN:
            noises.append(noise)
            above += np.count_nonzero(moving.effect > 0.0, axis=0)
        if (number := keeping.get(read)) is not None:
            first = number * CHAINS
            draws[members, first : first + CHAINS] = moving.effect[: draw_count - first].T
    averages = moving.averages()
    halves, square, variance = averages[:, SUMS.index("mean")], *(averages[:, SUMS.index(name)].mean(axis=0) for name in ("square of the mean", "variance"))
    mean, apart, spread, positive = np.empty(members.size), np.empty((members.size, 1)), np.empty(members.size), np.empty(members.size)
    mean[members], apart[members, 0] = halves.mean(axis=0), 0.5 * (halves[0] - halves[1])
    spread[members], positive[members] = variance + np.maximum(square - np.square(halves.mean(axis=0)), 0.0), above / (READS * CHAINS)
    wrong, whole = (float(np.sum(np.square(main._image(values, model)))) for values in (apart, mean[:, None]))
    log(
        f"posterior: model {model}: {CHAINS} chains, {BURN} + {READS} reads of {PASSES} passes; noise {np.mean(noises):.6g} from {float(main.noise[model]):.6g} at the fixed point; "
        f"the chains' error is {wrong / whole if whole else 0.0:.3g} of the score's variance"
    )
    return Posterior(mean=mean, variance=spread, positive=positive, draws=draws, noise=float(np.mean(noises)))
