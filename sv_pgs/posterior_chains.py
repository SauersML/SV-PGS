"""A trait's posterior given the shape of its learned prior, by sampling: the average of its effects and states of its chains.

Between linked records the posterior has many far modes, and any solution of a mean-field ascent is one of them. A Gibbs chain (``piece_chains``) goes from one to the next. What is averaged are the
means that each effect has given the others, which vary less than the effects drawn. The chains start where those stand that learned the trait's law (``sample_further``), or at the fixed point of a
fit that searched for its prior (``sample_posterior``). So a few reads of the genotypes bring them away from there (``BURN``), and each has a noise variance of its own, drawn given its residual
after every read. A yes/no trait's noise is 1, and its likelihood is written anew about the chains' mean log odds after every read that doesn't count.

After every read a chain also draws the overall size of its effects (``_factor``), for with few cases the data can hardly tell it. All effects times c and all their variances times c^2 leave the
prior's density of the effects as it was. What changes is the likelihood, a parabola in c for a measured trait (``parabolas``) and that of the people themselves for a yes/no one
(``yes_no_terms.Grown``), and the prior of the heritability that these variances expect (``prior_average.size_prior``).

The chains of a measured trait are in pairs whose normal random numbers have opposite signs (``PieceChains``). With many small effects the average is then as good as that of twice as many free chains,
with few effects or in a weak trait the gain is small, and with both there is none.

A score's interval needs the effects together, linked ones above all, so the draws kept are whole states of the chains."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from types import SimpleNamespace
from typing import Any, Callable, Iterable, NamedTuple, Sequence

import numba
import numpy as np

from sv_pgs._typing import F32Array, F64Array, I64Array
from sv_pgs.binary_likelihood import LOGISTIC_VARIANCE
from sv_pgs.compiled import compiled
from sv_pgs.effect_law import second_moment
from sv_pgs.fit_journal import Apart, arrived, once, pause
from sv_pgs.host_kernels import launch
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.piece_chains import Model, PieceChains, averaging_bytes
from sv_pgs.piece_sweeps import _MEAN
from sv_pgs.prior_average import expected_heritability, law_heritability, size_prior
from sv_pgs.progress import log
from sv_pgs.saved_values import Settled
from sv_pgs.scale_mixture import OwnPlaces, prior_second_moment
from sv_pgs.trait_data import Trait
from sv_pgs.visits import SUMS, Law
from sv_pgs.yes_no_chains import YesNoChains
from sv_pgs.yes_no_terms import Grown, Reference

# Measured (benchmarks.averages.reads_needed): in seven cases of measured traits with their laws held and pieces that move, after 2 + 8 reads of 10 passes from no effects, 16 chains lose
# .0006 of r2 against endless ones, .0011 in the worst case, and 32 lose .0004 and .0009. How long is chosen by hand: go on until the chains' own error, which the log states, is below what
# the scorer needs.
CHAINS, PASSES, BURN, READS = 16, 10, 2, 8
"""Chains, passes over a piece at each read of the genotypes, the reads before anything is averaged and those after."""

# How long the chains go on where they stood at the end of a fit on most of the same people, chosen by hand until benchmarks.second_fit has measured it: as few reads as leave the DRAW_COUNT
# of the fit one state of every chain after each.
BURN_AGAIN, READS_AGAIN = 1, 4
"""The reads before anything is averaged and those after, for chains that go on from an earlier fit's (``Stood``)."""

_HALVES = 2
"""The chains add up in two halves, a pair in one of them: how far these lie apart is the average's error."""


@compiled(parallel=True, nogil=True)
def _keep(states, draws):
    """``draws`` [members, chains] = the ``states`` [chains, members]."""
    for member in numba.prange(draws.shape[0]):
        for chain in range(draws.shape[1]):
            draws[member, chain] = states[chain, member]


def summing_bytes(laws: int, members: int) -> int:
    """The host's bytes that a model's sampling holds beside its chains: their halves' sums, one sum of their signs, and each effect's variance expected under each of the ``laws``. The draws lie in a
    file."""
    return averaging_bytes(_HALVES, members) + np.dtype(np.float64).itemsize * (1 + laws) * members


def sampling_save_bytes(members: int, people: int) -> int:
    """The copy of a sampling that is saved: its chains' effects and their residuals, within a read also as its pieces have left them, their halves' sums and one of their signs. The draws are not in it."""
    single, double = np.dtype(np.float32).itemsize, np.dtype(np.float64).itemsize
    return CHAINS * (single * members + (single + double) * people) + double * (_HALVES * len(SUMS) + 1) * members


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


Likelihood = Callable[[float], float]
"""Of a chain, with all its effects times e^x: what the log likelihood is then less what it is at x = 0. With little noise both are so high that their difference would be lost in their last digits."""


def parabolas(moving: PieceChains, whole: float, noise: F64Array) -> Iterable[Likelihood]:
    """The chains' ``Likelihood`` at their ``noise``, a parabola in e^x. ``whole``: the square of the trait's target."""
    left, both = moving.measured()

    def at(score: float, product: float, own: float, log_factor: float) -> float:
        grown = np.expm1(log_factor)
        return grown * (product - (1.0 + 0.5 * grown) * score) / own

    return [partial(at, *chain) for chain in zip(whole - 2.0 * both + left, whole - both, noise, strict=True)]


def rescaled(
    moving: PieceChains, likelihoods: Iterable[Likelihood], beside: F64Array, priors: Sequence[Callable[[float], float]], random: np.random.Generator,
) -> None:
    """A new overall size of every chain's effects given all else. ``beside``: the variances that the heritability is held against. ``priors``: each chain's of its size (``size_prior``)."""

    def density(likelihood: Likelihood, prior: Callable[[float], float], size: float) -> Callable[[float], float]:
        return lambda log_factor: likelihood(log_factor) + prior(size + 2.0 * log_factor)

    moving.resize(np.exp([_factor(density(*own), random) for own in zip(likelihoods, priors, moving.sizes - np.log(beside), strict=True)]))


@dataclass(frozen=True)
class LogOdds:
    """What the chains of a yes/no trait say of its people beside its effects b. The covariates' best coefficients are ``anchor`` - F F' C'W X b on average over the chains, with the people's ``weights`` W
    and the ``factor`` F, and F F' is their covariance given b. ``variance``: that of everybody's log odds with these coefficients."""

    anchor: F64Array
    factor: F64Array
    weights: F64Array
    variance: F64Array


@dataclass(frozen=True)
class Posterior(Apart):
    """A model's posterior: its effects' ``mean``, ``variance``, how often each was ``positive`` and its variance under the learned prior [members], ``draws`` of all of them together
    [members, K], the average ``noise`` variance, and the ``error`` of a sampled mean: how far its chains' halves lie apart, as a share of the score's variance (NaN: not sampled)."""

    settled = True

    mean: F64Array
    variance: F64Array
    positive: F64Array
    prior_variance: F64Array
    draws: F32Array
    noise: float
    error: float
    log_odds: LogOdds | None = None
    """Of a yes/no trait."""


def sample_posterior(main: Any, model: int, hyperparameters: Any, draws: F32Array, seed: int, own: OwnPlaces | None = None) -> Posterior:
    """The posterior of ``model`` at ``hyperparameters`` with any overall size, from its fixed point in ``main``. ``draws`` [members, K] takes its draws. ``own``: the trait's own records where
    ``main``'s are a group's."""

    sites = main.sites[model]
    trait = SimpleNamespace(  # what the chains read of a ``Trait``, in the metric of the fixed point
        gaussian=main.gaussian, target=main.projected_targets[model], degrees=int(main.residual_dimension[model]), noise=float(main.noise[model]),
        labels=None if sites is None else sites.labels, explained=lambda effects: main._image(effects, model).T,
    )

    def begun() -> _Beginning:
        part, every = main._part({model: hyperparameters}), np.arange(CHAINS)
        nodes, place = int(part.node_counts[0]), np.argsort(main.pieces.members)  # of each member among the pieces', the order of a ``Part``
        law = Law(part.log_density[0][:, :nodes], part.grid[0][:, :nodes], part.log_scale[0][place], classes=part.classes[0][place])
        fixed = Model(
            main.gaussian.adjusted, part.masks[0], trait.target, part.factors[0], part.squares[0][place], law, effect=part.held[0][_MEAN, place], residual=part.residuals[0],
        )
        return _Beginning(
            chains=lambda: PieceChains(
                main.gaussian.source, main.pieces, main.ties.group, main.sign, {0: fixed}, names=np.column_stack([0 * every, every]), sets=every * _HALVES // CHAINS, passes=PASSES, seed=seed,
                paired=sites is None,
            ),
            noise=np.full(CHAINS, trait.noise), priors=[size_prior(expected_heritability(main.prior, hyperparameters.coefficients, own))] * CHAINS,
            expected=prior_second_moment(main.prior, hyperparameters)[None],
        )

    return _Sampling(trait, draws, [seed, model], BURN).posterior(begun)


class Stood(NamedTuple):
    """Where the chains of an earlier fit ended: the ``effects`` of each [``CHAINS``, members], as many for each law and one law's after the other's, and the average ``noise`` variance."""

    effects: F32Array
    noise: float


def sample_further(starts: Any, draws: F32Array, seed: int, burn: int = BURN, stood: Stood | None = None) -> Posterior:
    """The posterior of a trait under the laws that the chains of ``starts`` hold (``law_learning.Starts``), each law with the same number of chains and with any overall size. They go on from
    where those stand, and their first ``burn`` reads don't count. ``draws`` as in ``sample_posterior``. With a measured trait's ``stood`` the ``starts`` give their laws alone: the chains go on from there, for fewer reads."""

    def begun() -> _Beginning:
        trait, laws, of_law = starts.trait, starts.laws, np.repeat(np.arange(starts.count), CHAINS // starts.count)
        priors = [size_prior(law_heritability(law, trait.own)) for law in laws]
        return _Beginning(
            chains=(lambda: starts.copied(CHAINS, PASSES)) if stood is None else (lambda: _moved_to(stood.effects, starts.copied(CHAINS, PASSES), trait)),
            noise=starts.noise[of_law] if stood is None else np.full(CHAINS, stood.noise), priors=[priors[law] for law in of_law],
            expected=np.stack([np.where(trait.own, second_moment(law) / trait.left, 0.0) for law in laws]), turn=None if trait.labels is None else starts.write_anew,
        )

    return _Sampling(starts.trait, draws, [seed, 0], burn if stood is None else BURN_AGAIN, None if stood is None else READS_AGAIN).posterior(begun)


def _moved_to(effects: F32Array, moving: Any, trait: Trait) -> Any:
    """The chains ``moving`` with these ``effects``: one read of the genotypes says what they leave of the target."""
    moving.go_on(**(moving.held() | {"effect": effects, "residuals": trait.target - trait.explained(effects.T)}))
    return moving


class _Beginning(NamedTuple):
    """What a walk begins with: how its ``chains`` are made, each chain's ``noise`` variance and prior of its size, each effect's variance ``expected`` at a size of 0 under each law that as many of the
    chains have, one after the other [laws, members], and what writes the likelihood of a yes/no trait anew about where the chains stand."""

    chains: Callable[[], PieceChains]
    noise: F64Array
    priors: Sequence[Callable[[float], float]]
    expected: F64Array
    turn: Callable[[YesNoChains], None] | None = None


class _Walk(NamedTuple):
    """What the chains leave: their sums' ``averages`` [halves, sums, members], how often each effect was ``above`` 0, and at every read that counts each chain's ``noises`` and ``sizes``."""

    averages: F64Array
    above: I64Array
    noises: F64Array
    sizes: F64Array


class _Sampling:
    """The chains of a ``trait``, which leave their states in ``draws``; their first ``burn`` reads don't count, and ``reads`` more do, ``READS`` where None. In a fit that was stopped between two reads, or within one, they go on from there, to the
    bit (``fit_journal``)."""

    journal_midway = True

    def __init__(self, trait: Trait, draws: F32Array, seed: Sequence[int], burn: int, reads: int | None = None) -> None:
        self._trait, self._draws, self._burn, self._reads = trait, draws, burn, READS if reads is None else reads
        self._moving: PieceChains | None = None
        self._random, self._noise = np.random.default_rng(seed), np.empty(0)
        self._noises: list[F64Array] = []
        self._sizes: list[F64Array] = []
        # Of a yes/no trait, summed over the states that count: how far everybody's log odds lie from the reference's and its square, and how far the covariates' best coefficients lie from its own.
        self._odds, self._beside = np.zeros((2, 0)), np.zeros(0)
        self._above, self._drawn = np.zeros(len(draws), dtype=np.int64), 0

    def posterior(self, begun: Callable[[], _Beginning]) -> Posterior:
        found = once("posterior", lambda: self._sampled(begun()), owner=self, keeps=True)
        if found.draws is self._draws:
            return found
        self._draws[:] = found.draws  # which a stopped fit's journal gave back in memory
        return replace(found, draws=self._draws)

    def _sampled(self, beginning: _Beginning) -> Posterior:
        trait, draws, broker = self._trait, self._draws, current_broker()
        # The chains that learned a law go before these are made, so nothing is asked for that they still have.
        self._noise, self._moving = beginning.noise, beginning.chains()
        with broker.reserve(HOST, summing_bytes(len(beginning.expected), draws.shape[0]), "a posterior's sums") if broker is not None else nullcontext():
            if beginning.turn is not None:
                self._odds, self._beside = np.zeros((2, trait.labels.size)), np.zeros(trait.gaussian.adjusted.columns.size)
            self._walk(self._moving, beginning.priors, beginning.turn)
            log_odds = None if beginning.turn is None else self._log_odds(self._moving.reference(0))
            # The chains are most of what this holds, and they go with the walk.
            averages, self._moving = self._moving.last_averages(), None
            found = _ended(trait, _Walk(averages, self._above, np.array(self._noises), np.array(self._sizes)), beginning.expected, draws)
            return replace(found, log_odds=log_odds)

    def _log_odds(self, reference: Reference) -> LogOdds:
        trait, states = self._trait, np.size(self._sizes)
        away, square = self._odds / states
        return LogOdds(
            anchor=reference.coefficients(trait.gaussian.adjusted.own, trait.outside) + self._beside / states, factor=reference.factor, weights=reference.weights,
            variance=np.maximum(square - np.square(away), 0.0),
        )

    def _walk(self, moving: PieceChains, priors: Sequence[Callable[[float], float]], anew: Callable[[YesNoChains], None] | None) -> None:
        """All reads of the ``moving`` chains. ``priors``: each chain's prior of its size. ``anew``: ``_Beginning.turn``."""
        trait, draws, random, burn, reads = self._trait, self._draws, self._random, self._burn, self._reads
        draw_count, chains, degrees = draws.shape[1], moving.model_count, float(trait.degrees)
        whole, measured = float(np.sum(np.square(trait.target))), trait.labels is None
        states = -(-draw_count // chains)
        if states > reads:
            raise ValueError(f"{draw_count} draws need {states} states of each of {chains} chains, which leave one after each of {reads} reads")
        # The states kept lie evenly over the reads that count, the last one among them.
        keeping = {burn + reads * (number + 1) // states - 1: number for number in range(states)}

        def turn(read: int) -> None:
            moving.read(self._noise)
            trait.gaussian.count.note(chains, "sampling")
            own = parabolas(moving, whole, self._noise) if anew is None else [*moving.grown()]
            rescaled(moving, own, self._noise if measured else np.full(chains, LOGISTIC_VARIANCE), priors, random)
            if measured:
                # Drawn given the residual alone, and kept as often as the prior of the size allows, which is held against the noise.
                drawn = moving.measured()[0] / random.chisquare(degrees, size=chains)
                gain = [prior(size - np.log(new)) - prior(size - np.log(old)) for prior, size, new, old in zip(priors, moving.sizes, drawn, self._noise)]
                self._noise = np.where(np.log(random.random(chains)) < gain, drawn, self._noise)
            if anew is not None and read < burn:
                anew(moving)
            elif anew is not None:
                self._note_people(moving, own)
            if read >= burn:
                self._noises.append(self._noise)
                self._sizes.append(moving.sizes.copy())
                self._above += moving.above()
            if (number := keeping.get(read)) is not None:
                first = number * chains
                launch(_keep, moving.states(), draws[:, first : first + chains])
                self._drawn = first + chains
            if read == burn - 1:
                moving.restart()  # here, not before the next read: a fit that goes on within that one has sums from it
            if anew is not None and read == burn + reads - 1:
                moving.moves_on("while its posterior was drawn")

        for read in range(burn + reads):
            self._go_on(moving, arrived())
            pause()
            once("read", partial(turn, read), whole=True)

    def _note_people(self, moving: YesNoChains, grown: Iterable[Grown]) -> None:
        """What the chains say of a yes/no trait's people as they stand, each at the size that its ``grown`` was asked for last."""
        for start in moving.laws:
            away = moving.predictors(start) - moving.reference(start).predictor
            self._odds += away.sum(axis=0), np.square(away).sum(axis=0)
        self._beside += np.sum([own.beside for own in grown], axis=0)

    def _go_on(self, moving: PieceChains, standing: dict[str, Any] | None) -> None:
        """From ``standing``, a ``journal_running``, of which nothing is kept: together it is as large as the chains."""
        if standing is None:
            return
        moving.go_on(**standing["chains"])
        self._random.bit_generator.state = standing["random"]
        self._noise, self._noises, self._sizes = (np.array(standing["noise"]), *([np.array(one) for one in standing[name]] for name in ("noises", "sizes")))
        self._above[:], self._odds[:], self._beside[:], self._drawn = standing["above"], standing["odds"], standing["beside"], standing["draws"].shape[1]
        self._draws[:, : self._drawn] = standing["draws"]

    def journal_state(self) -> None:
        """The posterior is all that the chains leave."""

    def journal_take(self, _state: None) -> None:
        """Nothing of the chains is asked for again."""

    def journal_running(self) -> dict[str, Any] | None:
        return None if self._moving is None else {
            "chains": self._moving.held(), "random": self._random.bit_generator.state, "noise": self._noise, "noises": self._noises, "sizes": self._sizes, "above": self._above,
            "odds": self._odds, "beside": self._beside,
            "draws": self._draws[:, : self._drawn].view(Settled),
        }


def _ended(trait: Trait, walk: _Walk, expected: F64Array, draws: F32Array) -> Posterior:
    """The posterior that the chains' ``walk`` found. ``expected`` [laws, members]: each effect's variance at a size of 0 under each law that as many of the chains had, one after the other."""
    averages, noises, sizes, (reads, chains) = walk.averages, walk.noises, walk.sizes, walk.sizes.shape
    halves, square, variance = averages[:, SUMS.index("mean")], *(averages[:, SUMS.index(name)].mean(axis=0) for name in ("square of the mean", "variance"))
    mean, apart = halves.mean(axis=0), 0.5 * (halves[0] - halves[1])
    spread, positive = variance + np.maximum(square - np.square(mean), 0.0), walk.above / (reads * chains)
    wrong, whole = (float(np.sum(np.square(own))) for own in trait.explained(np.column_stack([apart, mean])))
    error = wrong / whole if whole else 0.0
    log(
        f"posterior: {chains} chains, {reads} reads of {PASSES} passes that count; noise {np.mean(noises):.6g} from {trait.noise:.6g} at first; "
        f"variances times {np.exp(np.mean(sizes)):.3g}, {np.std(sizes):.2g} either way in the log; "
        f"the chains' error is {error:.3g} of the score's variance"
    )
    of_law = np.exp(sizes).mean(axis=0).reshape(len(expected), -1).mean(axis=1)
    return Posterior(
        mean=mean, variance=spread, positive=positive, prior_variance=of_law @ expected / len(expected), draws=draws, noise=float(np.mean(noises)),
        error=error,
    )
