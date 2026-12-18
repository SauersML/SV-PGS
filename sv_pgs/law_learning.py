"""The law of a trait's effects (``effect_law``), learned from samples of the effects on the fit's own genotypes, without the products of all records with each other: so for any number of records.

The samples are those of ``piece_chains.PieceChains``. The genotypes, the records' squares beyond the covariates and the pieces come as Stage 0 leaves them: nothing is solved or searched before. Every
start has a law of its own and several chains, and all chains are columns of the same reads. In a round the law is held. The pieces of the genome that move are drawn several times over; the others keep
their effects, which stay taken off in every person's residual. Half of a start's chains give one half of the slopes and the rest the other, so that their product has no sampling error in it. The noise of
a start is what its chains leave of the trait on average.

After its rounds a trait is asked whether it has settled (``settled``). If not, as many follow again as it has had, from where laws and chains stand, and only the new ones count.

The way from a start to the answer takes many rounds, and a law has a dozen numbers: a part of a large genome shows where they lie. So the rounds begin on a small part (``growing``), the rest of the genome
without effects and what it explains in the noise. Once the trait has settled there they go on with more of it, from where laws and chains stand, and at last with all. Only what all of it says is handed
out.

A yes/no trait's effects are on the log odds, with the people's exact likelihood (``yes_no_terms``), and its noise is 1. All chains write that likelihood about the same log odds: at first the
covariates' and what published scores say, and after a twentieth of the rounds, before a larger part of the genome, before those whose means are kept, and before reads under laws that are held for good (``Starts.turn``), what they have come to on average."""
from __future__ import annotations

import os
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import numpy as np

from sv_pgs import effect_law
from sv_pgs.binary_likelihood import LOGISTIC_VARIANCE
from sv_pgs.card_fits import CardStarts
from sv_pgs._typing import F64Array, I64Array
from sv_pgs.fit_journal import Apart, Gone, arrived, midway, once, pause
from sv_pgs.memory_broker import HOST, current_broker, each
from sv_pgs.piece_chains import PieceChains, chains_of, one_read
from sv_pgs.piece_sweeps import Part, entering
from sv_pgs.prior_average import law_excess
from sv_pgs.progress import log, spelled, tell
from sv_pgs.settled import CHAINS, Explained, OnLogOdds, Verdict, verdict
from sv_pgs.trait_data import Trait
from sv_pgs.visits import NO_EFFECT, SUMS, Law
from sv_pgs.yes_no_terms import Reference, about

NUMBERS = len(effect_law.TRAIT)

STARTS = ("few", "many")
"""Two starts of ``effect_law.start``: three records in a thousand act, or one in five. From "wide", where nearly all do and with very different sizes, a strong trait's law comes to the same place, but at one
step a round: it took 520 and 260 rounds where these two take 65."""

# Nine passes over the genome, chosen by hand among schedules of the learner with a table of all pairs, where half as many lost r2
# (benchmarks/results/learning_schedules): begin with as many as the steps' own error asks for.
ROUNDS, SHARE = 65, 8
"""How many rounds a law gets at first, and that an eighth of its pieces moves in each: nine passes over them, as the first round reads all twice."""

# How often a trait that hasn't settled gets as many rounds again, chosen by hand: end where the way of its laws says that more rounds won't settle it.
AGAIN = 3
"""How often a trait that hasn't settled gets as many rounds again as it has had: 520 in all at most."""

# How much of the genome a law begins on, chosen by hand: as much as tells its numbers within a step, from the people and the heritability.
FIRST, GROWS, RUN = 96, 8, 8
"""A law begins on so many pieces of the genome, about 100,000 records, and goes on with so many times more, until what would come next is over half of it: then with all. ``RUN`` pieces follow each other in
the genome, so that what LD brings in from pieces without effects comes at few borders."""

# How often a round draws the effects that move, chosen by hand: as often as makes the slopes' own error smallest for the time of a read.
PASSES = 10
"""How often a round draws the effects that move."""

# The share of a round's passes before those that count, chosen by hand: end it by the sampler's own error.
_BEFORE = 8
"""One part in so many of a round's passes goes before those that count."""

# When a yes/no trait's likelihood is first written anew, chosen by hand: as soon as its log odds have left the last ones by more than the terms bear.
_FIRST_TURN = 20
"""After one part in so many of the rounds a yes/no trait's likelihood is written anew."""

_TOLD = 6
"""How many of the rounds are told on the way, beside the last."""


def growing(count: int, first: int) -> list[Sequence[int]]:
    """Which of ``count`` stretches a law is learned from, part after part: ``first`` of them, in runs spread evenly over the genome, then ``GROWS`` times as many, and at last all."""
    parts, size = list[Sequence[int]](), first
    while 2 * size <= count:
        run = min(RUN, size)
        middles = (np.arange(size // run) + 0.5) * count / (size // run)
        parts.append((np.floor(middles - 0.5 * run).astype(np.int64)[:, None] + np.arange(run)).ravel().tolist())
        size *= GROWS
    return [*parts, range(count)]


def nothing_yet(trait: Trait, reference: Reference | None = None) -> Part:
    """The trait's model without effects; its chains bring their laws, of as many nodes as this one has. ``reference``: what a yes/no trait's likelihood is written about."""
    members, nodes = trait.own.size, 1 + effect_law.SPREAD.size
    none, masks, residuals, factor = np.zeros((members, 1)), trait.root[None], trait.target[None], trait.gaussian.unit_factor[0]
    if reference is not None:
        masks, residuals, factor = np.sqrt(reference.weights)[None], reference.residuals(trait.gaussian.adjusted.own, reference.predictor[None]), reference.factor
    return entering(
        trait.pieces, masks=masks, residuals=residuals, columns=trait.gaussian.adjusted.columns, factors=[factor], classes=np.zeros(members, dtype=np.int64),
        log_density=np.zeros((1, 1, nodes)), grid=np.zeros((1, 1, nodes)), log_scale=none, squares=trait.squares[:, None], mean=none, shift=none,
    )


_LAW_ARRAYS = ("its scale", "its chance to act", "its scale as the chains draw by it")
"""What each start's law has a record."""
_LEARNING_ARRAYS = (
    "its scale in the round before", "its chance then", "an effect's sum over half of the chains", "over the other half", "how often it was added to", "its mean over half of the chains", "over the other half",
)
"""What each start has a record beside them until its chains go on elsewhere."""


def laws_bytes(starts: int, members: int, learning: bool) -> int:
    """The host's bytes of the laws of a trait's ``starts`` beside its chains, while they are learned or later."""
    return np.dtype(np.float64).itemsize * starts * (len(_LAW_ARRAYS) + learning * len(_LEARNING_ARRAYS)) * members


def standing_bytes(chains: int, members: int, people: int) -> int:
    """The host's bytes of where so many ``chains`` stand, their effects and residuals, while others are made that go on from there."""
    return chains * (np.dtype(np.float32).itemsize * members + np.dtype(np.float64).itemsize * people)


def learning_save_bytes(starts: int, chains: int, members: int, people: int) -> int:
    """The copy of ``starts`` that is saved, of so many ``chains`` in all: these' effects and residuals, within a read also as its pieces have left them, the effects' sums over each half and how often
    they were added to."""
    single, double = np.dtype(np.float32).itemsize, np.dtype(np.float64).itemsize
    return chains * (single * members + (single + double) * people) + double * (2 * starts + 1) * members


class Starts:
    """The chains of ``count`` starts of a trait, side by side, and all that has an entry for each record: ``learned`` sees numbers, slopes by piece and means, so the same calls can stand for a card.
    What the chains add up at a piece becomes slopes there, so no start holds sums by record. A stretch is what a piece has of the trait's own records: the others say nothing about its law, and a
    piece without any own is no stretch."""

    def __init__(self, trait: Trait, columns: effect_law.OwnColumns, base: F64Array, count: int, chains: int, passes: int, seed: int) -> None:
        start, chain = np.divmod(np.arange(count * chains), chains)
        self.trait, self.count, self._each, self._columns, self._base, self._seed = trait, count, chains, columns, base, seed
        self.laws: list[effect_law.Nodes] = []
        self.noise, self.seconds, stretches = np.full(count, trait.noise), 0.0, trait.stretches
        self.stretches, self._pieces = list(stretches.values()), list(stretches)
        sets, broker, members, self._counted = 2 * start + 2 * chain // chains, current_broker(), trait.own.size, trait.counted
        self._lease = None if broker is None else broker.reserve(HOST, laws_bytes(count, members, learning=True), "the laws that are learned")
        if self._lease is not None:
            self._lease.release_with(self)
        self._total, self._visits = np.zeros((count, 2, members)), np.zeros(members)
        self._parts, self._often = effect_law.pieces_of(len(self.stretches)), (passes * np.bincount(sets))[:, None, None]
        self._slopes: dict[int, list[np.ndarray]] = {}
        self._midway = False
        self.moving = self._chains(np.column_stack([start, chain]), sets, passes, passes // _BEFORE, NUMBERS)

    def _chains(self, names: I64Array, sets: I64Array, passes: int, before: int = 0, numbers: int = 0) -> PieceChains:
        """Chains of these ``names``, each one's start and its number there, that have no effects yet."""
        trait, count = self.trait, self.count
        alone = None if trait.outside is None else self._about(trait.outside)
        return PieceChains(
            trait.gaussian.source, trait.ties.group, trait.ties.sign, [trait.gaussian.adjusted] * count, [chains_of(nothing_yet(trait, alone), len(names))], names=names,
            sets=sets, passes=passes, before=before, numbers=numbers, seed=self._seed, yes_no=None if alone is None else dict.fromkeys(range(count), alone),
        )

    def copied(self, chains: int, passes: int) -> PieceChains:
        """So many ``chains`` that go on from where these stand, under the same laws: as many copies of each, with random numbers of their own. Their sums are in two sets, one for each half of the
        chains of every start, so that no chain has copies in both. The ones here go before those are made: nothing is read or learned here any more, and the laws and the noise stay."""
        if "moving" not in vars(self):
            raise RuntimeError("the chains that learned this law have gone on elsewhere already, which they do once")
        copies, rest = divmod(chains, self.count * self._each)
        if not copies or rest:
            raise ValueError(f"{chains} chains aren't as many copies of each of {self.count * self._each}")
        origin = np.repeat(np.arange(self.count * self._each), copies)
        (start, chain), held, laws, broker = np.divmod(origin, self._each), self.moving.held(), self.moving.laws, current_broker()
        members, people, weighed = held["effect"].shape[1], held["residuals"].shape[1], self.moving.weighed
        del self.moving, self._total, self._visits
        if self._lease is not None:
            self._lease.resize(laws_bytes(self.count, members, learning=False))
        # No number that one of these chains has: the random numbers go by it.
        number = self._each + copies * chain + np.arange(chains) % copies
        with nullcontext() if broker is None else broker.reserve(HOST, standing_bytes(self.count * self._each, members, people), "where the chains stood that learned a law"):
            moving = self._chains(np.column_stack([start, number]), 2 * chain // self._each, passes)
            moving.laws.update(laws)
            moving.weighed = weighed
            moving.go_on(held["residuals"][origin], 0, held.get("about"))
            for into, stood in zip(moving.effect, origin):
                into[:] = held["effect"][stood]
            return moving

    def _about(self, score: np.ndarray) -> Reference:
        return about(self.trait.labels, self.trait.gaussian.adjusted.own, score, self._counted)

    def turn(self) -> None:
        """The likelihood of a yes/no trait is written anew, about the mean log odds of all chains as they stand. One for all starts, so its people have one weight each and a piece one table. That of a
        measured trait is the same about any."""
        began = time.perf_counter()
        if self.trait.labels is not None:
            reference = self._about(np.mean([self.moving.predictors(start).mean(axis=0) for start in range(self.count)], axis=0))
            for start in range(self.count):
                self.moving.write_about(start, reference)
        self.seconds += time.perf_counter() - began

    def hold(self, laws: Sequence[effect_law.Nodes]) -> None:
        """Each start's chains draw from its law from now on."""
        self.laws = list(laws)
        for start, law in enumerate(laws):
            scale = np.where(self.trait.own, law.log_scale - np.log(self.trait.left), NO_EFFECT)
            self.moving.laws[start] = Law(law.log_weight[None], law.log_variance[None], scale, acting=law.acting, acts=law.acts, rates=law.rates, stretches=law.stretches)

    def hold_at(self, numbers: Sequence[np.ndarray]) -> None:
        """``hold`` at the laws of these numbers."""
        self.hold([effect_law.nodes_of(own, self._columns, self._base) for own in numbers])

    def parts(self, first: int) -> list[Sequence[int]]:
        """The stretches that a law is learned from, part after part (``growing``)."""
        return growing(len(self.stretches), first)

    def rounds(self, share: int, part: Sequence[int]) -> list[Sequence[int]]:
        """The stretches of ``part`` in ``share`` sets, or as many as it has stretches, each spread over the whole genome, for rounds in which only one of them moves."""
        return [part[first::share] for first in range(min(share, len(part)))]

    def read(self, stretches: Sequence[int] | None = None, keep: bool = False) -> None:
        """The ``stretches`` move, and ``slopes`` has theirs; or all do, for their effects alone. Then each start's noise is what its chains leave, for a yes/no trait 1 as before.
        ``keep``: the effects' means in this read count for ``means``."""
        if not self._midway:
            self._slopes = {}
        began, trait, self._midway, self.moving.saves = time.perf_counter(), self.trait, False, midway()
        pieces = None if stretches is None else [self._pieces[at] for at in stretches]
        residuals = trait.gaussian.source.together(one_read, (self.moving, np.repeat(self.noise, self._each), pieces, partial(self._gather, pieces is not None, keep)))
        trait.gaussian.count.note(self.count * self._each, "learning")
        if trait.labels is None:
            self.noise = np.square(residuals).sum(axis=1).reshape(self.count, self._each).mean(axis=1) / trait.degrees
        self.seconds += time.perf_counter() - began

    def explained(self) -> np.ndarray:
        """What ``settled.Explained`` takes of the chains as they stand after a read [chains of all starts, people]: their residuals, or everybody's log odds for a yes/no trait."""
        if self.trait.labels is None:
            return self.moving.residuals()
        return np.concatenate([self.moving.predictors(start) for start in range(self.count)])

    def _gather(self, slopes: bool, keep: bool, piece: int, rows: np.ndarray, sums: np.ndarray) -> None:
        """What the starts keep of a piece's ``sums`` over this read [sets, laws, records of the piece]."""
        found = (sums / self._often).reshape(self.count, 2, *sums.shape[1:])
        if keep:
            self._total[:, :, rows] += found[:, :, SUMS.index("mean")]
            self._visits[rows] += 1.0
        if slopes:
            mine = self.trait.own[rows]
            own, rows = found[:, :, len(SUMS) :].compress(mine, axis=3), rows[mine]
            own[:, :, 0] -= np.stack([self.moving.laws[start].acting[rows] for start in range(self.count)])[:, None]
            self._slopes[piece] = [effect_law.slopes_of(one, self._columns[rows], self._parts) for one in own]

    def slopes(self, moved: Sequence[int], parts: int) -> list[list[np.ndarray]]:
        """Of each start, what ``effect_law.Update.take`` wants of the stretches that ``moved`` in the last read: [halves, ``parts``, numbers] from each."""
        if parts != self._parts:
            raise ValueError(f"the slopes were added up in {self._parts} parts a stretch, not {parts}")
        return [[self._slopes[self._pieces[at]][start] for at in moved] for start in range(self.count)]

    def means(self) -> np.ndarray:
        """The effects' means over the reads that were kept since the last call, per standard deviation of the genotypes' scale [starts, halves, records]. Every record of the trait's own needs one."""
        found = self._total / np.where(self.trait.own, self._visits, 1.0)
        self.restart()
        return found

    def restart(self) -> None:
        """The reads that were kept so far no longer count."""
        self._total[:], self._visits[:] = 0.0, 0.0

    def held(self) -> dict[str, Any]:
        """All that starts made in the same way need to ``go_on`` elsewhere to the bit, once they ``hold`` the same laws. Within a read that is what its pieces have said so far, too."""
        chains = self.moving.held()
        slopes = {"slopes": self._slopes} if "midway" in chains else {}
        return {"chains": chains, "noise": self.noise, "total": self._total, "visits": self._visits, "seconds": self.seconds, **slopes}

    def go_on(self, chains: dict[str, Any], noise: np.ndarray, total: np.ndarray, visits: np.ndarray, seconds: float, slopes: dict[int, list[np.ndarray]] | None = None) -> None:
        self._midway, self._slopes = slopes is not None, deepcopy(slopes or {})
        self.moving.go_on(**chains)
        self.noise, self.seconds, self._total[:], self._visits[:] = np.array(noise), seconds, total, visits


@dataclass
class _Standing(Apart):
    """What the rounds so far leave to the next ones."""

    starts: dict[str, Any]
    updates: list[dict[str, Any]]
    explained: dict[str, Any] | None
    ways: list[list[dict]]
    seconds: float


class _Rounds:
    """The rounds of ``learned``. In a fit that was stopped among them they go on after the last one that its journal has, or within the one after it, to the bit (``fit_journal``)."""

    journal_midway = True

    def __init__(
        self, starts: Starts, names: Sequence[str], updates: list[effect_law.Update], explained: Explained | None, rounds: int, share: int, again: int, parts: Sequence[Sequence[int]],
    ) -> None:
        self._starts, self._names, self._updates, self._explained, self._again, self._share, self._parts = starts, names, updates, explained, again, share, parts
        self.ways: list[list[dict]] = [[] for _update in updates]
        self.took: list[tuple[int, int]] = []
        """How many stretches each part had, and how many rounds it took."""
        self._began, self._midway = time.perf_counter(), False
        self._begin(parts[0], rounds)

    @property
    def seconds(self) -> float:
        return time.perf_counter() - self._began

    def run(self) -> None:
        with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:
            rounds, fewest = self._rounds, min(self._rounds, 2 * self._share)
            self._learn(pool, self._again)
            for part in self._parts[1:]:
                # The law comes from nearby: at first only as many rounds as its last half needs to move every piece, and in all as many at most as the first part gets.
                self._begin(part, fewest)
                self._restart()
                self._learn(pool, self._again and self._again + int(np.log2(rounds / fewest)))

    def _begin(self, part: Sequence[int], rounds: int) -> None:
        """Laws and chains go on from where they are with the stretches of ``part``, at first for so many ``rounds``."""
        self._part, self._sets, self._places = part, self._starts.rounds(self._share, part), {stretch: place for place, stretch in enumerate(part)}
        self._rounds, self._late, self._found = rounds, rounds - rounds // 2, list[dict]()
        if rounds // 2 < len(self._sets):
            raise ValueError(f"the last {rounds // 2} of the rounds can't move all of {len(self._sets)} sets of pieces")
        self._clock, self._moved = time.perf_counter(), 0
        for update in self._updates:
            update.begin(len(part), rounds)

    def _learn(self, pool: ThreadPoolExecutor, again: int) -> None:
        """The rounds with one part of the genome, until the trait has settled there or has had as many ``again`` so often."""
        first = 0
        while True:
            if not first:
                self._arrive()
                once("the way to the first laws", self._way, whole=True)
                pause()
            for turn in range(first, self._rounds):
                self._arrive()
                once("round", partial(self._round, turn, pool), whole=True)
                pause()
            self._arrive()
            # An answer of its own: a fit that goes on later in its rounds doesn't have the laws of these.
            if not again or once("whether the trait has settled", self._settled, whole=True):
                self.took.append((len(self._part), self._rounds))
                return
            first, again = self._rounds, again - 1
            self._go_on()

    def found(self) -> list[dict]:
        """The laws after the rounds so far."""
        if not self._found:
            with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:
                self._found = each(pool, lambda start, update: update.found(partial(self._excess, start)), range(len(self._updates)), self._updates)
        return self._found

    def _excess(self, start: int, numbers: np.ndarray | None = None) -> effect_law.Excess | None:
        """Of the law that a start's chains draw from, or of that with these ``numbers``."""
        starts = self._starts
        law = starts.laws[start] if numbers is None else effect_law.nodes_of(numbers, starts._columns, starts._base)
        return law_excess(law, starts.trait.own, starts._columns, float(starts.noise[start]) if starts.trait.labels is None else LOGISTIC_VARIANCE)

    def _settled(self) -> bool:
        assert self._explained is not None
        told = verdict(self._names, self._explained, self.found())
        if not told.settled:
            log(f"the effects' law hasn't settled after {self._rounds} rounds{self._where}, so as many follow again: {'; '.join(told.reasons)}")
            tell("the trait hasn't settled yet, so as many rounds follow again")
        return told.settled

    def _go_on(self) -> None:
        """As many rounds follow as there were. Laws and chains go on from where they are, and at the end only the new rounds count: a law is found from the later half of all (``effect_law.Update``)."""
        self._late, self._rounds, self._found = self._rounds, 2 * self._rounds, []
        self._clock, self._moved = time.perf_counter(), 0
        for update in self._updates:
            update.go_on(self._rounds)
        self._restart()

    def _restart(self) -> None:
        """What chains explained and their effects' means begin anew."""
        if self._explained is not None:
            self._explained.restart()
        self._starts.restart()

    @property
    def _where(self) -> str:
        whole = len(self._starts.stretches)
        return "" if len(self._part) == whole else f" on {len(self._part)} of {whole} pieces of the genome"

    def _arrive(self) -> None:
        if (standing := arrived()) is not None:
            self.journal_take(standing)

    def _ready(self, anew: bool) -> None:
        """The chains draw from the laws as they are now, and a yes/no trait's likelihood is written ``anew``. Where a stopped fit goes on within a read, that was done before it began."""
        if anew and not self._midway:
            self._starts.turn()
        self._midway = False
        self._starts.hold_at([update.numbers for update in self._updates])

    def _way(self) -> None:
        """From no effects to those of the first laws."""
        self._ready(anew=self._rounds < _FIRST_TURN or self._part is not self._parts[0])
        self._starts.read(self._part)
        self._moved += len(self._part)

    def _round(self, turn: int, pool: ThreadPoolExecutor) -> None:
        starts, updates, keep = self._starts, self._updates, turn >= self._late
        self._ready(anew=turn > 0 and turn in (self._rounds // _FIRST_TURN, self._late))
        moved = self._part if turn == 0 else self._sets[turn % len(self._sets)]
        places = [self._places[stretch] for stretch in moved]
        starts.read(moved, keep=keep)
        self._moved += len(moved)
        if self._explained is not None and keep:
            self._explained.add(starts.explained(), 2 * (turn - self._late) // (self._rounds - self._late))
        gains = each(pool, lambda start, update, slopes: update.take(places, slopes, self._excess(start)), range(len(updates)), updates, starts.slopes(moved, updates[0].pieces))
        if turn % max(self._rounds // _TOLD, 1) == 0 or turn == self._rounds - 1:
            if to_do := (self._rounds - turn - 1) * len(self._part) / len(self._sets):
                left = (time.perf_counter() - self._clock) * to_do / self._moved
                tell(f"learning how large effects are: round {turn + 1} of {self._rounds}{self._where}, about {spelled(left)} left for these rounds")
            farthest, odds = [None] * len(updates), ""
            if starts.trait.labels is not None:  # a chain that runs away shows here
                farthest = [round(float(own), 1) for own in np.abs(starts.explained()).reshape(len(updates), -1).max(axis=1)]
                odds = f"; the farthest log odds of each start: {', '.join(map(str, farthest))}"
            for update, gain, noise, far, way in zip(updates, gains, starts.noise, farthest, self.ways, strict=True):
                way.append({"round": len(update.by_round) - 1, "promised": gain, "noise": float(noise), "farthest": far, "numbers": update.numbers[:NUMBERS].tolist()})
            log(f"the effects' law, round {turn + 1} of {self._rounds}{self._where}: {self.seconds:.1f} s, {starts.seconds:.1f} s of them in reads; the next step promises {max(gains):.2f} nats at most{odds}; "
                f"{', '.join(effect_law.TRAIT)}: {'; '.join(f'{name} ' + ', '.join(f'{number:.3g}' for number in update.by_round[-1][:NUMBERS]) for name, update in zip(self._names, updates))}")

    def journal_state(self) -> _Standing:
        explained = None if self._explained is None else vars(self._explained)
        return _Standing(self._starts.held(), [vars(update) for update in self._updates], explained, self.ways, self.seconds)

    journal_running = journal_state

    def journal_take(self, standing: _Standing | Gone) -> None:
        if isinstance(standing, Gone):  # the rounds ended with an error, and nothing goes on from there
            return
        self._starts.go_on(**standing.starts)
        self._midway = "slopes" in standing.starts
        for update, own in zip(self._updates, standing.updates, strict=True):
            vars(update).update(deepcopy(own))
        if self._explained is not None:
            vars(self._explained).update(deepcopy(standing.explained))
        self.ways, self._began = standing.ways, time.perf_counter() - standing.seconds
        if (last := [update.before[0] for update in self._updates if update.before is not None]):
            self._starts.hold_at(last)  # the laws of the last round


def learned(
    starts: Starts, names: Sequence[str], levels: Sequence[float], columns: int, rounds: int, share: int, seed: int, explained: Explained | None = None, again: int = 0, first: int = FIRST,
) -> tuple[list[dict], np.ndarray]:
    """What ``effect_law.Update.found`` gives of each law, with the ``way`` there, the ``seconds``, the number of ``rounds`` and the ``parts`` that they were with (``_Rounds.took``), and the effects' means over the last half of these. Each law begins at a start of
    ``effect_law``, one of the ``names``, with the expected variance of an effect in ``levels``, and has numbers for that many ``columns``. ``explained`` is told of every read whose means are
    kept, and until the trait has settled by it, as many ``rounds`` follow again as there were, ``again`` times at most. ``first``: how many stretches it begins on (``Starts.parts``). In a fit with a journal the ``starts`` have ``Starts.held`` and ``go_on``."""
    if again and explained is None:
        raise ValueError("whether a trait has settled is asked of what its chains explain")
    updates = [effect_law.Update(name, level, columns, len(starts.stretches), rounds, seed) for name, level in zip(names, levels, strict=True)]
    on_the_way = _Rounds(starts, names, updates, explained, rounds, share, again, starts.parts(first))
    once("the law's rounds", on_the_way.run, owner=on_the_way, keeps=True)
    found = on_the_way.found()
    seconds = round(on_the_way.seconds, 1)
    return [{**own, "way": way, "seconds": seconds, "rounds": len(update.by_round), "parts": on_the_way.took} for own, way, update in zip(found, on_the_way.ways, updates, strict=True)], starts.means()


def _begun(trait: Trait, columns: effect_law.OwnColumns, base: F64Array, count: int, chains: int, passes: int, seed: int) -> Starts | CardStarts:
    """``Starts`` where the fit has its genotypes."""
    if trait.gaussian.array_module is np:
        return Starts(trait, columns, base, count, chains, passes, seed)
    return CardStarts(trait, columns, base, count, chains, passes, passes // _BEFORE, seed)


def under(trait: Trait, law: effect_law.Nodes, *, seed: int) -> Starts | CardStarts:
    """The chains of a measured trait whose law is given: as many as learn one, after as many reads of all genotypes."""
    nothing = effect_law.OwnColumns(np.zeros(law.acting.size), np.zeros((law.acting.size, 0)))  # no number of a law is asked for
    side = _begun(trait, nothing, law.log_scale, 1, len(STARTS) * CHAINS, PASSES, seed)
    side.hold([law])
    for _read in range(ROUNDS // SHARE + 1):
        side.read()
    return side


def averaged(starts: Starts, burn: int, kept: int) -> np.ndarray:
    """The effects' means under the laws that the starts hold, as ``Starts.means`` gives them."""
    starts.turn()
    for read in range(burn + kept):
        starts.read(keep=read >= burn)
    return starts.means()


class Learned(NamedTuple):
    """What ``learn`` gives, an entry for each start."""

    laws: list[dict]
    """``learned``'s."""
    means: np.ndarray
    """The effects' means over the last half of the rounds, by each half of the chains, per standard deviation of the genotypes' scale [starts, halves, records]; 0 for one that isn't the trait's own."""
    noise: np.ndarray
    chains: Starts | CardStarts
    """Where the chains stopped, with the laws of the last round."""
    verdict: Verdict
    """Whether the trait has settled."""


def learn(
    trait: Trait, columns: effect_law.OwnColumns, base: F64Array, starts: Sequence[str] = STARTS, *, seed: int,
    rounds: int = ROUNDS, share: int = SHARE, chains: int = CHAINS, passes: int = PASSES, again: int = AGAIN, first: int = FIRST,
) -> Learned:
    """The law of the ``trait`` from each of the ``starts``. ``columns`` and ``base`` [records], per standard deviation beyond the covariates, are the law's (``effect_law.nodes_of``); what they say of
    a record that isn't the trait's own changes nothing. ``rounds`` is how many it gets at first, and ``again`` how often at most as many follow again (``learned``). ``first``: how many pieces of the genome it begins on."""
    side = _begun(trait, columns, base, len(starts), chains, passes, seed)
    if trait.labels is None:
        explained = Explained(trait.target, len(starts), chains)
    else:
        explained = OnLogOdds(trait.labels, trait.gaussian.adjusted.own, trait.counted, len(starts), chains)
    # The moment's variance is the mean over the trait's own records, a law's level that of a record whose log scale is 0.
    level = trait.expected / float(np.exp(base[trait.own]).mean())
    laws, means = learned(side, starts, [level] * len(starts), columns.shape[1], rounds, share, seed, explained, again, first)
    return Learned(laws, means, side.noise, side, verdict(starts, explained, laws))
