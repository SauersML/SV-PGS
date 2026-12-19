"""A trait's posterior given the shape of its learned prior, by sampling: the average of its effects and states of its chains.

Between linked records the posterior has many far modes, and any solution of a mean-field ascent is one of them. A Gibbs chain (``piece_chains``) goes from one to the next. What is averaged are the
means that each effect has given the others, which vary less than the effects drawn. The chains start where those stand that learned the trait's law, and read on until they tell the size of their score
well enough (``sample_further``).
Or they start at the fixed point of a fit that searched for its prior, and a few reads of the genotypes bring them away from there (``sample_posterior``, ``BURN``). Each has a noise variance of its
own, drawn given its residual after every read. A yes/no trait has the metric of its fit, where the noise is 1.

After every read a chain also draws the overall size of its effects (``_factor``), for with few cases the data can hardly tell it. All effects times c and all their variances times c^2 leave the
prior's density of the effects as it was. What changes is the likelihood, a parabola in c, and the prior of the heritability that these variances expect (``prior_average.size_prior``).

The chains of a measured trait are in pairs whose normal random numbers have opposite signs (``PieceChains``). With many small effects the average is then as good as that of twice as many free chains,
with few effects or in a weak trait the gain is small, and with both there is none.

A score's interval needs the effects together, linked ones above all, so the draws kept are whole states of the chains."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from types import SimpleNamespace
from typing import Any, Callable, NamedTuple, Sequence

import numba
import numpy as np

from sv_pgs._typing import BoolArray, F32Array, F64Array, I64Array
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

# Measured with 100,000 people, a million records and laws learned once, after 4 reads (``READS_ON``), three times each by turns: 16 chains have the r2 of 32 in a weak trait, to .0001, and .0003 more (.0002
# either way) in one with 10,000 effects. In a small case, 20,000 records and a weak trait, they have .0007 less (.0003) of .0107; no reads went on until ``_certain`` then. In seven cases with given laws, after
# 2 + 8 reads of 10 passes from no effects, 16 chains lose .0006 of r2 against endless ones, .0011 in the worst case, and 32 lose .0004 and .0009. The borders of the pieces moved from read to read there; since they
# stay, these cases lose more. How long is chosen by hand: go on until the chains' own error, which the log states, is below what the scorer needs.
CHAINS, PASSES, BURN, READS = 16, 10, 2, 8
"""Chains, passes over a piece at each read of the genotypes, the reads before anything is averaged and those after."""

# Measured against 2 + 8 reads, 100,000 people, where the first stretch is enough, with borders that moved (``CHAINS``): on 8 fresh traits with 100,000 records r2 is .0001 lower (.0008 either way;
# .0036 in the worst trait), at a million records .0005 in four fits of one trait. As many people have their true score in the 90 % intervals, to .001. After 2 reads it is .0016 and .0007 lower, and .0087 in the worst trait. With borders
# that stay, at a million records, 16 chains after 4 reads have the r2 of 32 after 4 + 24 in a weak trait, to .0001, and .0003 less (.0002) in one with 10,000 effects. 4 are also the
# fewest that leave the DRAW_COUNT of a fit one state of every chain after each. The longest is a bound of the work: of 128 fits with 1,000 people 3 came to it.
READS_ON, LONGEST = 4, 32
"""The reads of the first stretch and of the longest one, for chains that go on under the law they stood under before (``sample_further``). Only the last stretch counts, and it is the first after which
the chains are ``_certain``."""

# With 1,000 people and the true law the score's slope lies .050 from the exact one after 4 reads (root mean square of 48 draws; 8 are off by more than .05), for the chains are still on their way from a
# size of 1. By these limits it is .017, and 1 is. A mean that is off by a quarter of the posterior's deviation widens an interval by 3 % (the root of 1 + 1/16), so more reads tell a weak trait nothing.
SURE, PART = 0.025, 0.25
"""How far off the size of the chains' score may be: this share of it, or this part of its posterior deviation where that is more."""

# Chosen by hand until benchmarks.second_fit has measured it: some people are new.
BURN_AGAIN = 1
"""The reads before anything is averaged, for chains that go on from an earlier fit's (``Stood``)."""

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


def rescaled(
    moving: PieceChains, trait: Trait, noise: F64Array, beside: F64Array, priors: Sequence[Callable[[float], float]], random: np.random.Generator,
) -> F64Array:
    """A new overall size of every chain's effects given all else. ``beside``: the variances that the heritability is held against. ``priors``: each chain's of its size (``size_prior``).
    One read of the genotypes says what the effects explain of the ``trait``, and the residuals become what that leaves. As the target less the residuals that a chain carries it would be
    their rounding where the effects are next to nothing, and a large factor would make a score of it that no effect stands behind. Returns the target's product with what
    each chain's effects explained of it before, by the genotypes: what the residuals before have to say too (``_agree``)."""
    explained = trait.explained(moving.states().T)
    scores, products = np.einsum("ci,ci->c", explained, explained), explained @ trait.target

    def density(chain: int) -> Callable[[float], float]:
        def at(log_factor: float) -> float:
            # The likelihood less that of the size as it is: with little noise both are so high that their difference would be lost in their last digits.
            grown = np.expm1(log_factor)
            return grown * (products[chain] - (1.0 + 0.5 * grown) * scores[chain]) / noise[chain] + priors[chain](moving.sizes[chain] + 2.0 * log_factor - np.log(beside[chain]))

        return at

    factors = np.exp([_factor(density(chain), random) for chain in range(noise.size)])
    moving.resize(factors, trait.target - factors[:, None] * explained)
    return products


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
        fixed = Model(main.gaussian.adjusted, part.masks[0], part.residuals[0], part.factors[0], part.squares[0][place], law, effect=part.held[0][_MEAN, place])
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


def sample_further(starts: Any, draws: F32Array, seed: int, burn: int = 0, stood: Stood | None = None) -> Posterior:
    """The posterior of a measured trait under the laws that the chains of ``starts`` hold (``law_learning.Starts``), each law with the same number of chains and with any overall size. They go on from
    where those stand, their first ``burn`` reads don't count, and then come stretches of ``READS_ON`` to ``LONGEST`` reads. ``draws`` as in ``sample_posterior``. With ``stood`` the ``starts`` give their
    laws alone: the chains go on from there, and ``BURN_AGAIN`` reads don't count."""

    def begun() -> _Beginning:
        trait, laws, of_law = starts.trait, starts.laws, np.repeat(np.arange(starts.count), CHAINS // starts.count)
        priors = [size_prior(law_heritability(law, trait.own)) for law in laws]
        return _Beginning(
            chains=(lambda: starts.copied(CHAINS, PASSES)) if stood is None else (lambda: _moved_to(stood.effects, starts.copied(CHAINS, PASSES), trait)),
            noise=starts.noise[of_law] if stood is None else np.full(CHAINS, stood.noise), priors=[priors[law] for law in of_law],
            expected=np.stack([np.where(trait.own, second_moment(law) / trait.left, 0.0) for law in laws]),
        )

    return _Sampling(starts.trait, draws, [seed, 0], burn if stood is None else BURN_AGAIN, READS_ON, LONGEST).posterior(begun)


def _moved_to(effects: F32Array, moving: Any, trait: Trait) -> Any:
    """The chains ``moving`` with these ``effects``: one read of the genotypes says what they leave of the target."""
    moving.go_on(**(moving.held() | {"effect": effects, "residuals": trait.target - trait.explained(effects.T)}))
    return moving


class _Beginning(NamedTuple):
    """What a walk begins with: how its ``chains`` are made, each chain's ``noise`` variance and prior of its size, and each effect's variance ``expected`` at
    a size of 0 under each law that as many of the chains have, one after the other [laws, members]."""

    chains: Callable[[], PieceChains]
    noise: F64Array
    priors: Sequence[Callable[[float], float]]
    expected: F64Array


class _Walk(NamedTuple):
    """What the chains leave: their sums' ``averages`` [halves, sums, members], how often each effect was ``above`` 0, and at every read that counts each chain's ``noises`` and
    ``sizes``."""

    averages: F64Array
    above: I64Array
    noises: F64Array
    sizes: F64Array


class _Sampling:
    """The chains of a ``trait``, which leave their states in ``draws``; their first ``burn`` reads don't count, and ``reads`` more do, ``READS`` where None. Where the ``longest`` stretch is more than these
    and the chains aren't ``_certain`` after them, twice as many follow and count in their place, and so on. In a fit that was stopped between two reads, or within one, they go on from there, to the bit
    (``fit_journal``)."""

    journal_midway = True

    def __init__(self, trait: Trait, draws: F32Array, seed: Sequence[int], burn: int, reads: int | None = None, longest: int = 0) -> None:
        self._trait, self._draws, self._burn, self._reads, self._longest = trait, draws, burn, READS if reads is None else reads, longest
        self._moving: PieceChains | None = None
        self._random, self._noise = np.random.default_rng(seed), np.empty(0)
        self._noises: list[F64Array] = []
        self._sizes: list[F64Array] = []
        self._products: list[F64Array] = []
        # Whether each chain has left its first size yet, now and after every read of this stretch.
        self._moved: BoolArray = np.empty(0, dtype=bool)
        self._marks: list[BoolArray] = []
        self._before = np.empty(0)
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
            targets = [trait.target] * len(beginning.expected)
            self._walk(self._moving, targets, beginning.priors, len(beginning.expected))
            # The chains are most of what this holds, and they go with the walk.
            averages, self._moving = self._moving.last_averages(), None
            return _ended(trait, _Walk(averages, self._above, np.array(self._noises), np.array(self._sizes)), beginning.expected, draws)

    def _walk(self, moving: PieceChains, targets: Sequence[Any], priors: Sequence[Callable[[float], float]], laws: int) -> None:
        """All reads of the ``moving`` chains. ``targets``: the trait's target as they take it. ``priors``: each chain's prior of its size. As many chains have each of the ``laws``, one's after the other's."""
        trait, draws, random, burn, reads = self._trait, self._draws, self._random, self._burn, self._reads
        draw_count, chains, degrees = draws.shape[1], moving.model_count, float(trait.degrees)
        measured = trait.labels is None
        states = -(-draw_count // chains)
        if states > reads:
            raise ValueError(f"{draw_count} draws need {states} states of each of {chains} chains, which leave one after each of {reads} reads")

        def turn(read: int, count: int) -> bool:
            """The read of this number among the ``count`` of its stretch; before 0 it isn't in one yet. Returns whether it was the last of all."""
            moving.read(self._noise)
            trait.gaussian.count.note(chains, "sampling")
            # Before the size step, which writes the residuals anew from the genotypes: after it they would agree with these whatever the read had done.
            carried = moving.measured(targets)[2]
            sized = moving.sizes.copy()
            explained = rescaled(moving, trait, self._noise, self._noise if measured else np.full(chains, LOGISTIC_VARIANCE), priors, random)
            _agree(trait.target, explained, carried, self._noise)
            self._moved = self._moved | (moving.sizes != sized)
            if measured:
                # Drawn given the residual alone, and kept as often as the prior of the size allows, which is held against the noise.
                drawn = moving.measured(targets)[0] / random.chisquare(degrees, size=chains)
                gain = [prior(size - np.log(new)) - prior(size - np.log(old)) for prior, size, new, old in zip(priors, moving.sizes, drawn, self._noise)]
                self._noise = np.where(np.log(random.random(chains)) < gain, drawn, self._noise)
            if read >= 0:
                self._noises.append(self._noise)
                self._sizes.append(moving.sizes.copy())
                self._products.append(moving.measured(targets)[2])
                self._marks.append(self._moved)
                self._above += moving.above()
            # The states kept lie evenly over the reads of a stretch, the last one among them.
            if (number := {count * (number + 1) // states - 1: number for number in range(states)}.get(read)) is not None:
                first = number * chains
                launch(_keep, moving.states(), draws[:, first : first + chains])
                self._drawn = first + chains
            if read not in (-1, count - 1):
                return False
            if read >= 0:
                if 2 * count > self._longest or _certain(np.array(self._products), np.array(self._sizes), self._before, np.array(self._marks), laws):
                    return True
                log(f"after {count} reads the size of the chains' score isn't certain enough: these don't count, but {2 * count} more do")
            # Here, not before the next read: a fit that goes on within that one has sums from it. A save of this one that is still being written holds draws that nobody asks for any more.
            moving.restart()
            self._noises, self._sizes, self._products, self._marks, self._before, self._drawn = [], [], [], [], moving.sizes.copy(), 0
            self._above[:] = 0
            return False

        self._before, self._moved = moving.sizes.copy(), np.zeros(chains, dtype=bool)
        read, count, ended = -burn, reads, False
        while not ended:
            self._go_on(moving, arrived())
            pause()
            ended = once("read", partial(turn, read, count), whole=True)
            read, count = (0, 2 * count) if read == count - 1 else (read + 1, count)

    def _go_on(self, moving: PieceChains, standing: dict[str, Any] | None) -> None:
        """From ``standing``, a ``journal_running``, of which nothing is kept: together it is as large as the chains."""
        if standing is None:
            return
        moving.go_on(**standing["chains"])
        self._random.bit_generator.state = standing["random"]
        self._noise, self._before, self._moved = np.array(standing["noise"]), np.array(standing["before"]), np.array(standing["moved"])
        self._noises, self._sizes, self._products, self._marks = ([np.array(one) for one in standing[name]] for name in ("noises", "sizes", "products", "marks"))
        self._above[:], self._drawn = standing["above"], standing["draws"].shape[1]
        self._draws[:, : self._drawn] = standing["draws"]

    def journal_state(self) -> None:
        """The posterior is all that the chains leave."""

    def journal_take(self, _state: None) -> None:
        """Nothing of the chains is asked for again."""

    def journal_running(self) -> dict[str, Any] | None:
        return None if self._moving is None else {
            "chains": self._moving.held(), "random": self._random.bit_generator.state, "noise": self._noise, "noises": self._noises, "sizes": self._sizes, "products": self._products,
            "marks": self._marks, "moved": self._moved, "before": self._before, "above": self._above, "draws": self._draws[:, : self._drawn].view(Settled),
        }


def _certain(products: F64Array, sizes: F64Array, before: F64Array, moved: BoolArray, laws: int) -> bool:
    """Whether the chains tell well enough how large their score is (``SURE``, ``PART``). ``products`` [reads, chains]: of the target with what each explains of it, and ``sizes`` the logs of their overall
    sizes, which each had ``before`` these reads. What is off is the products' mean, by how far the pairs of chains with one of the ``laws`` lie apart, and what is left of the way from where the
    chains began: at most as much as the whole way to their mean, by the sizes, for these are what takes longest to get there. ``moved`` [reads, chains]: whether a chain had left its first size by
    then. The states of those that hadn't say where the chains began, so the mean has to be the same without them."""
    if not moved.any():
        return False
    renewed = products[moved]
    if abs(float(products.mean() - renewed.mean())) > max(SURE * abs(float(renewed.mean())), PART * float(renewed.std())):
        return False
    size, deviation = abs(float(products.mean())), float(products.std())
    pairs = products.mean(axis=0).reshape(laws, -1, 2).mean(axis=2)
    error = np.sqrt(np.sum(np.square(pairs - pairs.mean(axis=1, keepdims=True))) / (pairs.size - laws) / pairs.size)
    way = abs(float(sizes.mean() - before.mean()))
    allowed = max(SURE * size, PART * deviation)
    return bool(error <= allowed and way * deviation <= allowed * float(sizes.std()))


def _agree(target: F64Array, explained: F64Array, carried: F64Array, noise: F64Array) -> None:
    """An error where the residuals that a chain has carried through a read aren't what its effects leave of the ``target``. Both are the target's product with what each chain's effects explain of it:
    ``explained`` by the genotypes, ``carried`` by the residuals as the read left them. ``noise``: each chain's variance of it."""
    whole = float(np.sum(np.square(target)))
    off = np.abs(explained - carried)
    # Residuals that are off by a hundredth of the noise's standard deviation, over all people together, say the same of every effect. The effects are held in single precision.
    if not np.all(off <= 0.01 * np.sqrt(whole * noise) + np.finfo(np.float32).eps * whole):
        raise FloatingPointError(f"the chains' residuals aren't what their effects leave of the trait: their products with it are {off.max():.3g} apart, of {whole:.3g} in all. This is a fault of the program.")


def _ended(trait: Trait, walk: _Walk, expected: F64Array, draws: F32Array) -> Posterior:
    """The posterior that the chains' ``walk`` found. ``expected`` [laws, members]: each effect's variance at a size of 0 under each law that as many of the chains had, one after the other."""
    averages, noises, sizes, (reads, chains) = walk.averages, walk.noises, walk.sizes, walk.sizes.shape
    halves, square, variance = averages[:, SUMS.index("mean")], *(averages[:, SUMS.index(name)].mean(axis=0) for name in ("square of the mean", "variance"))
    mean, apart = halves.mean(axis=0), 0.5 * (halves[0] - halves[1])
    spread, positive = variance + np.maximum(square - np.square(mean), 0.0), walk.above / (reads * chains)
    wrong, whole = (float(np.sum(np.square(own))) for own in trait.explained(np.column_stack([apart, mean])))
    if not np.isfinite(wrong + whole):
        raise FloatingPointError("the effects' means are no finite numbers.")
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
