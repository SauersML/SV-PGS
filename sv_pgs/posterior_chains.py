"""A trait's posterior given the shape of its learned prior, by sampling: the average of its effects and states of its chains.

Between linked records the posterior has many far modes, and any solution of a mean-field ascent is one of them. A Gibbs chain (``piece_chains``) goes from one to the next. What is averaged are the
means that each effect has given the others, which vary less than the effects drawn. The chains start at the fit's fixed point, so a few reads of the genotypes bring them away from it (``BURN``),
and each has a noise variance of its own, drawn given its residual after every read. A yes/no trait has the metric of its fit, where the noise is 1.

After every read a chain also draws the overall size of its effects (``_factor``), for with few cases the data can hardly tell it. All effects times c and all their variances times c^2 leave the
prior's density of the effects as it was. What changes is the likelihood, a parabola in c, and the prior of the heritability that these variances expect (``prior_average.size_prior``).

A score's interval needs the effects together, linked ones above all, so the draws kept are whole states of the chains.

Where cards hold the genotypes, the chains are there too (``card_sampler``), and only their averages, their states and the sizes of their residuals come here. Fits side by side are sampled
together there, for a card has hardly more work with many traits than with one. On several cards all run this file's loop side by side, each for its own people and with the same random
numbers."""
from __future__ import annotations

import hashlib
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple, Sequence

import numpy as np

from sv_pgs._typing import F32Array, F64Array, I64Array
from sv_pgs.binary_likelihood import LOGISTIC_VARIANCE
from sv_pgs.card_genotypes import People
from sv_pgs.card_sampler import CardSampler, LaidOut, Prior
from sv_pgs.card_shares import Share
from sv_pgs.dual_solve import BlockWork
from sv_pgs.memory_broker import HOST, current_broker, to_host
from sv_pgs.piece_chains import SUMS, PieceChains, averaging_bytes, chains_bytes, chains_of
from sv_pgs.piece_sweeps import Part
from sv_pgs.prior_average import size_prior
from sv_pgs.progress import log
from sv_pgs.scale_mixture import OwnPlaces, kind_log_density, log_scale, prior_second_moment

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
    moving: PieceChains | CardSampler, targets: Sequence[Any], wholes: Sequence[float], noise: F64Array, beside: F64Array, priors: Sequence[Callable[[float], float]],
    randoms: Sequence[np.random.Generator],
) -> None:
    """A new overall size of every chain's effects given all else, of equally many chains of each trait. ``targets``: the traits' targets as ``moving`` takes them, ``wholes`` their squares.
    ``beside``: the variances that the heritability is held against."""
    left, both = moving.measured(targets)
    owner = np.arange(noise.size) * len(priors) // noise.size
    scores, products = np.asarray(wholes)[owner] - 2.0 * both + left, np.asarray(wholes)[owner] - both

    def density(chain: int) -> Callable[[float], float]:
        def at(log_factor: float) -> float:
            # The likelihood less that of the size as it is: with little noise both are so high that their difference would be lost in their last digits.
            grown = np.expm1(log_factor)
            return grown * (products[chain] - (1.0 + 0.5 * grown) * scores[chain]) / noise[chain] + priors[owner[chain]](moving.sizes[chain] + 2.0 * log_factor - np.log(beside[chain]))

        return at

    moving.resize(np.exp([_factor(density(chain), randoms[owner[chain]]) for chain in range(noise.size)]), targets)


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


class _Asked(NamedTuple):
    """The posterior of ``model`` at ``hyperparameters``, from its fixed point in ``main``: the ``prior`` of its effects' overall size, and ``draws`` [members, K], which take its draws."""

    main: Any
    model: int
    hyperparameters: Any
    prior: Callable[[float], float]
    draws: F32Array
    seed: int

    def alike(self) -> bytes:
        """The same for those that one sampler on a card takes side by side."""
        main, digest = self.main, hashlib.sha256(repr((self.seed, self.draws.shape[1])).encode())
        for values in (main.ties.group, main.sign, main.prior.kinds, to_host(main.gaussian.covariates)):
            digest.update(np.ascontiguousarray(values))
        return digest.digest()


def sample_posterior(main: Any, model: int, hyperparameters: Any, draws: F32Array, seed: int, own: OwnPlaces | None = None) -> Posterior:
    """The posterior of ``model`` at ``hyperparameters`` with any overall size, from its fixed point in ``main``. ``draws`` [members, K] takes its draws. ``own``: the trait's own records where
    ``main``'s are a group's."""
    asked = _Asked(main, model, hyperparameters, size_prior(main.prior, hyperparameters.coefficients, own), draws, seed)
    expected, broker = prior_second_moment(main.prior, hyperparameters), current_broker()
    if main.gaussian.array_module is not np:
        main.leave_cards()
        return _ended(main, model, main.gaussian.source.together(_sampled, asked, last=True), expected, draws)
    part = main._part({model: hyperparameters})
    nbytes = sampling_bytes(CHAINS, draws.shape[0], main.sample_count, part.grid.shape[-1])
    with broker.reserve(HOST, nbytes, "a posterior's chains") if broker is not None else nullcontext():
        targets = [np.asarray(main.projected_targets[model], dtype=np.float64)]
        # The chains are most of what this holds, and they go with the walk.
        walk, = _walked([asked], chains_from(main, part, CHAINS, _HALVES, PASSES, seed), targets)
        return _ended(main, model, walk, expected, draws)


class _Walk(NamedTuple):
    """What the chains leave: their sums' ``averages`` [halves, sums, members], how often each effect was ``above`` 0, and at every read that counts each chain's ``noises`` and ``sizes``."""

    averages: F64Array
    above: I64Array
    noises: F64Array
    sizes: F64Array


def _sampled(source: Any, requests: list[_Asked]) -> BlockWork:
    """The walk of each of ``requests`` on the cards of ``source``. All that are alike go side by side, which changes nothing for any of them."""

    def answers() -> list[_Walk]:
        found, names = dict[int, _Walk](), [asked.alike() for asked in requests]
        for name in dict.fromkeys(names):
            places = [place for place, own in enumerate(names) if own == name]
            found.update(zip(places, _on_cards(source, [requests[place] for place in places]), strict=True))
        return [found[place] for place in range(len(requests))]

    return BlockWork(answers=answers)


def _on_cards(source: Any, asked: Sequence[_Asked]) -> list[_Walk]:
    main = asked[0].main
    covariates = np.asarray(to_host(main.gaussian.covariates), dtype=np.float64)
    laid = LaidOut(source.array_module, source.held_records(), main.ties.group, main.sign, covariates, CHAINS * len(asked))
    found = laid.shares.run(lambda share: _walked(asked, *_seated(source.array_module, laid, share, asked), keeps=share.number == 0))
    return [walks[0]._replace(averages=laid.together([walk.averages for walk in walks])) for walks in zip(*found, strict=True)]


def _seated(cupy: Any, laid: LaidOut, share: Share, asked: Sequence[_Asked]) -> tuple[CardSampler, Any]:
    """The chains of all of ``asked`` from where these stand, on the current card, which has this ``share`` of the people, and there the targets [asked][person], both in units of
    r = W (z - X m - C g)."""
    (covariates, layouts), (owner, chain) = laid.on_card[share.number], np.divmod(np.arange(CHAINS * len(asked)), CHAINS)

    def each(values: Callable[[Any, int], Any]) -> list[Any]:
        return [values(own.main, own.model) for own in asked]

    def of_people(values: Callable[[Any, int], Any]) -> Any:
        return share.placed(cupy, np.stack(each(values)))

    def of_records(values: Sequence[Any]) -> Any:
        return cupy.asarray(np.stack([np.asarray(own, dtype=np.float32) for own in values], axis=1))

    # Each trait has classes and a lattice of its own: the group's kinds of records are the same for all, and nothing has the nodes past a trait's last.
    densities = [np.exp(kind_log_density(own.main.prior, own.hyperparameters.coefficients)) for own in asked]
    nodes = max(own.shape[1] for own in densities)
    density, node_exp = np.zeros((len(asked), len(densities[0]), nodes)), np.zeros((len(asked), nodes))
    for own, of_kinds, variances, here in zip(asked, density, node_exp, densities, strict=True):
        of_kinds[:, : here.shape[1]], variances[: here.shape[1]] = here, np.exp(own.main.prior.log_variance_grid)
    law = Prior(
        of_records(each(lambda main, model: main.member_squares[:, model])), of_records([log_scale(own.main.prior, own.hyperparameters.coefficients) for own in asked]),
        cupy.asarray(asked[0].main.prior.kinds, dtype=np.int32), cupy.asarray(density, dtype=np.float32), cupy.asarray(node_exp, dtype=np.float32),
    )
    residuals = of_people(lambda main, model: main.root[:, model] * main.residual[model])
    targets = of_people(lambda main, model: main.root[:, model] * main.projected_targets[model])
    state = People(cupy, [covariates] * len(asked), of_people(lambda main, model: main.weights[:, model]), residuals[cupy.asarray(owner)], owner, share)
    return CardSampler(
        cupy, layouts, state, law, cupy.repeat(of_records(each(lambda main, model: main.mean[:, model])), CHAINS, axis=1),
        names=np.column_stack([0 * chain, chain]), sets=_HALVES * owner + chain * _HALVES // CHAINS, passes=PASSES, seed=asked[0].seed,
    ), targets


def _walked(asked: Sequence[_Asked], moving: PieceChains | CardSampler, targets: Any, keeps: bool = True) -> list[_Walk]:
    """All reads of the ``moving`` chains, ``CHAINS`` for each of ``asked``, one's after the other's, which leave their states in its ``draws`` where it ``keeps`` them: of cards side by side only one
    does. ``targets``: the models' targets as the chains take them."""
    mains, own = [(one.main, one.model) for one in asked], [slice(first, first + CHAINS) for first in range(0, CHAINS * len(asked), CHAINS)]
    randoms, priors = [np.random.default_rng([one.seed, one.model]) for one in asked], [one.prior for one in asked]
    noise, measured = np.repeat([float(main.noise[model]) for main, model in mains], CHAINS), [main.sites[model] is None for main, model in mains]
    wholes = [float(np.sum(np.square(main.projected_targets[model], dtype=np.float64))) for main, model in mains]
    noises, sizes, above = [], [], [np.zeros(len(one.draws), dtype=np.int64) for one in asked]
    draw_count = asked[0].draws.shape[1]
    states = -(-draw_count // CHAINS)
    # The states kept lie evenly over the reads that count, the last one among them.
    keeping = {BURN + READS * (number + 1) // states - 1: number for number in range(states)}
    for read in range(BURN + READS):
        if read == BURN:
            moving.restart()
        moving.read(noise)
        rescaled(moving, targets, wholes, noise, np.where(np.repeat(measured, CHAINS), noise, LOGISTIC_VARIANCE), priors, randoms)
        if any(measured):
            # Drawn given the residual alone, and kept as often as the prior of the size allows, which is held against the noise.
            left, noise = moving.measured(targets)[0], noise.copy()
            for place in np.flatnonzero(measured):
                (main, model), here, random, prior = mains[place], own[place], randoms[place], priors[place]
                drawn = left[here] / random.chisquare(float(main.residual_dimension[model]), size=CHAINS)
                gain = [prior(size - np.log(new)) - prior(size - np.log(old)) for size, new, old in zip(moving.sizes[here], drawn, noise[here])]
                noise[here] = np.where(np.log(random.random(CHAINS)) < gain, drawn, noise[here])
        if read >= BURN:
            noises.append(noise)
            sizes.append(moving.sizes.copy())
            for so_far, here in zip(above, own):
                so_far += moving.above(here)
        if keeps and (number := keeping.get(read)) is not None:
            first = number * CHAINS
            for one, here in zip(asked, own):
                one.draws[:, first : first + CHAINS] = moving.states(here)[: draw_count - first].T
    averages = moving.averages()
    return [
        _Walk(averages[_HALVES * place : _HALVES * (place + 1)], above[place], np.array(noises)[:, here], np.array(sizes)[:, here]) for place, here in enumerate(own)
    ]


def _ended(main: Any, model: int, walk: _Walk, expected: F64Array, draws: F32Array) -> Posterior:
    """The posterior that the chains' ``walk`` found. ``expected``: each effect's variance under the prior at a size of 0."""
    averages, noises, sizes = np.asarray(walk.averages, dtype=np.float64), walk.noises, walk.sizes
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
