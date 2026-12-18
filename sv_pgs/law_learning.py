"""The law of a trait's effects (``effect_law``), learned from samples of the effects on the fit's own genotypes, without the products of all records with each other: so for any number of records.

The samples are those of ``piece_chains.PieceChains``. The genotypes, the records' squares beyond the covariates and the pieces come as Stage 0 leaves them: nothing is solved or searched before. Every
start has a law of its own and several chains, and all chains are columns of the same reads. In a round the law is held. The pieces of the genome that move are drawn several times over; the others keep
their effects, which stay taken off in every person's residual. Half of a start's chains give one half of the slopes and the rest the other, so that their product has no sampling error in it. The noise of
a start is what its chains leave of the trait on average.

After its rounds a trait is asked whether it has settled (``settled``). If not, it keeps the law that it has, and the fit says so: more rounds gain nothing (``ROUNDS``).

The way from a start to the answer takes many rounds, and a law has a dozen numbers: a part of a large genome shows where they lie. So the rounds begin on a small part (``growing``), the rest of the genome
without effects and what it explains in the noise. Then they go on with more of it, from where laws and chains stand, and at last with all. Only what all of it says is handed out.

A yes/no trait's effects are on the log odds, with the people's exact likelihood (``yes_no_terms``), and its noise is 1. All chains write that likelihood about the same log odds: at first the
covariates' and what published scores say, and after a twentieth of the rounds, before a larger part of the genome, before those whose means are kept, and before reads under laws that are held for good (``Starts.turn``), what they have come to on average."""
from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import numpy as np

from sv_pgs import effect_law
from sv_pgs.card_fits import CardStarts
from sv_pgs._typing import F64Array, I64Array
from sv_pgs.fit_journal import Apart, Gone, arrived, midway, once, pause
from sv_pgs.memory_broker import HOST, current_broker, each
from sv_pgs.piece_chains import LAYOUTS, Model, PieceChains, one_read
from sv_pgs.progress import log, spelled, tell
from sv_pgs.settled import CHAINS, Explained, OnLogOdds, Verdict, verdict
from sv_pgs.trait_data import Trait
from sv_pgs.visits import NO_EFFECT, SUMS, Law
from sv_pgs.yes_no_chains import YesNoChains
from sv_pgs.yes_no_terms import Reference, about

NUMBERS = len(effect_law.TRAIT)

STARTS = ("few", "many")
"""Two starts of ``effect_law.start``: three records in a thousand act, or one in five. From "wide", where nearly all do and with very different sizes, a strong trait's law comes to the same place, but at one
step a round: it took 520 and 260 rounds where these two take 65."""

# Nine passes over the genome, chosen by hand among schedules of the learner with a table of all pairs, where half as many lost r2
# (benchmarks/results/learning_schedules): begin with as many as the steps' own error asks for.
ROUNDS, SHARE = 65, 8
"""How many rounds a law gets, and that an eighth of its pieces moves in each: nine passes over them, as the first round reads all twice. Going on for as long again where a trait hadn't settled, up to three
times, gained nothing: r2 changed by -.0043 (standard error .0029; 15 measured traits of 10,000 people and 10,000 records, two seeds each, c3b61781)."""

# How much of the genome a law begins on, chosen by hand: as much as tells its numbers within a step, from the people and the heritability.
FIRST, GROWS, RUN = 96, 8, 8
"""A law begins on so many pieces of the genome, about 100,000 records, and goes on with so many times more, until what would come next is over half of it: then with all. ``RUN`` pieces follow each other in
the genome, so that what LD brings in from pieces without effects comes at few borders."""

# How many rounds a further part gets, chosen by hand: as few as give the law that everything at once gives. Down to ``2 * SHARE`` their last half still moves every piece.
LATER = ROUNDS
"""How many rounds a law gets with each further part of the genome, the last one of everything too. Fewer aren't enough where the first part misleads: with all 15 strong records of a trait in it, 32 rounds lost
.0096 of r2 (standard error .0047) and 16 lost .0127 (.0062) against everything at once, and the fit still counted as settled (100,000 people, a million records, one seed, 967ab1c5; ``strong_on_weak``)."""

# How often a round draws the effects that move, chosen by hand: as often as makes the slopes' own error smallest for the time of a read.
PASSES = 10
"""How often a round draws the effects that move."""

# The share of a round's passes before those that count, chosen by hand: end it by the sampler's own error.
_BEFORE = 8
"""One part in so many of a round's passes goes before those that count."""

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


def nothing_yet(trait: Trait, reference: Reference | None = None) -> Model:
    """The trait without effects; its chains bring their laws, of as many nodes as this one has. ``reference``: what a yes/no trait's likelihood is written about."""
    adjusted, nodes = trait.gaussian.adjusted, np.zeros((1, 1 + effect_law.SPREAD.size))
    law = Law(nodes, nodes, np.broadcast_to(0.0, trait.own.size))
    return Model(adjusted, trait.root, trait.target, trait.gaussian.unit_factor[0], trait.squares, law) if reference is None else Model.yes_no(adjusted, reference, trait.labels, law)


_LEARNING_ARRAYS = ("an effect's sum over half of the chains", "over the other half", "how often it was added to", "its mean over half of the chains", "over the other half")
"""What each start has a record until its chains go on elsewhere."""
_ASKED_ARRAYS = ("its scale", "its chance to act", "the variance that it expects of an effect")
"""What there is of each start's law a record beside them, once it is asked for at all records at the end."""


def laws_bytes(starts: int, members: int) -> int:
    """The host's bytes of the laws of a trait's ``starts`` beside its chains, while they are learned."""
    return np.dtype(np.float64).itemsize * starts * (len(_LEARNING_ARRAYS) + len(_ASKED_ARRAYS)) * members


def standing_bytes(chains: int, members: int, people: int) -> int:
    """The host's bytes of where so many ``chains`` stand, their effects and residuals, while others are made that go on from there."""
    return chains * (np.dtype(np.float32).itemsize * members + np.dtype(np.float64).itemsize * people)


def learning_save_bytes(starts: int, chains: int, members: int, people: int) -> int:
    """The copy of ``starts`` that is saved, of so many ``chains`` in all: these' effects and residuals, within a read also as its pieces have left them, the effects' sums over each half and how often
    they were added to."""
    single, double = np.dtype(np.float32).itemsize, np.dtype(np.float64).itemsize
    return chains * (single * members + (single + double) * people) + double * (2 * starts + 1) * members


class _Learned(NamedTuple):
    """A start's law as its chains take it, a ``visits.Law`` that is worked out for a piece's members when that is drawn. A large genome's first rounds move few pieces, and all records would take longer than these."""

    log_density: np.ndarray
    grid: np.ndarray
    acts: np.ndarray
    rates: np.ndarray
    stretches: np.ndarray
    law: Callable[[np.ndarray | slice], effect_law.Nodes]
    trait: Trait

    @classmethod
    def of(cls, law: Callable[[np.ndarray | slice], effect_law.Nodes], trait: Trait) -> _Learned:
        nodes = law(slice(0))
        return cls(nodes.log_weight[None], nodes.log_variance[None], nodes.acts, nodes.rates, nodes.stretches, law, trait)

    def at(self, members: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        law, trait = self.law(members), self.trait
        return np.zeros(members.size, dtype=np.uint8), np.where(trait.own[members], law.log_scale - np.log(trait.left[members]), NO_EFFECT), law.acting


def _law_at(numbers: np.ndarray, columns: effect_law.OwnColumns, base: F64Array, records: np.ndarray | slice) -> effect_law.Nodes:
    return effect_law.nodes_of(numbers, columns.at(records), base[records])


class Starts:
    """The chains of ``count`` starts of a trait, side by side, and all that has an entry for each record: ``learned`` sees numbers, slopes by piece and means, so the same calls can stand for a card.
    What the chains add up at a piece becomes slopes there, so no start holds sums by record. A stretch is what a piece has of the trait's own records: the others say nothing about its law, and a
    piece without any own is no stretch."""

    def __init__(self, trait: Trait, columns: effect_law.OwnColumns, base: F64Array, count: int, chains: int, passes: int, seed: int) -> None:
        start, chain = np.divmod(np.arange(count * chains), chains)
        self.trait, self.count, self._each, self._columns, self._base, self._seed = trait, count, chains, columns, base, seed
        self._laws: list[Callable[[np.ndarray | slice], effect_law.Nodes]] = []
        self.noise, self.seconds, stretches = np.full(count, trait.noise), 0.0, trait.stretches
        self.stretches, self._pieces = list(stretches.values()), list(stretches)
        sets, broker, members, self._counted = 2 * start + 2 * chain // chains, current_broker(), trait.own.size, trait.counted
        self._lease = None if broker is None else broker.reserve(HOST, laws_bytes(count, members), "the laws that are learned")
        if self._lease is not None:
            self._lease.release_with(self)
        self._total, self._visits = np.zeros((count, 2, members)), np.zeros(members)
        self._parts, self._often = effect_law.pieces_of(len(self.stretches)), (passes * np.bincount(sets))[:, None, None]
        self._slopes: dict[int, list[np.ndarray]] = {}
        self._midway = False
        self.moving = self._chains(np.column_stack([start, chain]), sets, passes, passes // _BEFORE, NUMBERS)

    def _chains(self, names: I64Array, sets: I64Array, passes: int, before: int = 0, numbers: int = 0, layouts: int = 1, paired: bool = False) -> PieceChains:
        """Chains of these ``names``, each one's start and its number there, that have no effects yet. ``layouts``, ``before``, ``paired``: ``PieceChains``', the last two for a measured trait alone."""
        trait = self.trait
        model = nothing_yet(trait, None if trait.outside is None else self._about(trait.outside))
        given = trait.gaussian.source, trait.pieces, trait.ties.group, trait.ties.sign, dict.fromkeys(range(self.count), model)
        named = {"names": names, "sets": sets, "passes": passes, "numbers": numbers, "seed": self._seed, "layouts": layouts}
        return PieceChains(*given, **named, before=before, paired=paired) if trait.labels is None else YesNoChains(*given, **named)

    def copied(self, chains: int, passes: int) -> PieceChains:
        """So many ``chains`` that go on from where these stand, under the same laws: as many copies of each, with random numbers of their own. Their sums are in two sets, one for each half of the
        chains of every start, so that no chain has copies in both. A measured trait's are in pairs. The ones here go before those are made: nothing is read or learned here any more, and the
        laws and the noise stay."""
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
            self._lease.release()
        # No number that one of these chains has: the random numbers go by it.
        number = self._each + copies * chain + np.arange(chains) % copies
        with nullcontext() if broker is None else broker.reserve(HOST, standing_bytes(self.count * self._each, members, people), "where the chains stood that learned a law"):
            moving = self._chains(np.column_stack([start, number]), 2 * chain // self._each, passes, layouts=LAYOUTS, paired=self.trait.labels is None)
            moving.laws.update(laws)
            moving.weighed = weighed
            moving.go_on(held["residuals"][origin], 0, **({} if self.trait.labels is None else {"about": held["about"], "cuts": held["cuts"][:1]}))
            for into, stood in zip(moving.effect, origin):
                into[:] = held["effect"][stood]
            return moving

    def _about(self, score: np.ndarray, variance: float = 0.0) -> Reference:
        return about(self.trait.labels, self.trait.gaussian.adjusted.own, score, self._counted, variance)

    def turn(self) -> None:
        """The likelihood of a yes/no trait is written anew, about the mean log odds of all chains as they stand and their variance, a person's on average. One for all starts, so its people have one weight each and a piece one table. That of a
        measured trait is the same about any."""
        began = time.perf_counter()
        if self.trait.labels is not None:
            self.write_anew(self.moving)
        self.seconds += time.perf_counter() - began

    def write_anew(self, moving: YesNoChains) -> None:
        """``turn`` for ``moving`` chains of a yes/no trait, these or their copies."""
        odds = self._log_odds(moving)
        reference = self._about(odds.mean(axis=0), float(odds[:, self._counted].var(axis=0, ddof=1).mean()))
        for start in range(self.count):
            moving.write_about(start, reference)

    @property
    def laws(self) -> list[effect_law.Nodes]:
        """Each start's law at all records, worked out anew whenever it is asked for: the chains take theirs piece by piece."""
        return [law(slice(None)) for law in self._laws]

    def hold(self, laws: Sequence[effect_law.Nodes]) -> None:
        """Each start's chains draw from its law from now on."""
        self._hold([law.at for law in laws])

    def hold_at(self, numbers: Sequence[np.ndarray]) -> None:
        """``hold`` at the laws of these numbers."""
        self._hold([partial(_law_at, np.array(own), self._columns, self._base) for own in numbers])

    def _hold(self, laws: list[Callable[[np.ndarray | slice], effect_law.Nodes]]) -> None:
        self._laws = laws
        self.moving.laws.update({start: _Learned.of(law, self.trait) for start, law in enumerate(laws)})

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
        return self._log_odds(self.moving)

    def moves(self, freely: bool) -> None:
        """How a yes/no trait's chains move goes by how they did just before (``freely``), or it stays as it is now, so that what they are at leaves the posterior as it is."""
        if freely:
            self.moving.settling = True
        else:
            self.moving.stay()

    def took(self) -> np.ndarray:
        """The share of the steps that the people of each start's chains took, for a yes/no trait (``YesNoChains.took``)."""
        return self.moving.took()[0].reshape(self.count, self._each).mean(axis=1)

    def _log_odds(self, moving: YesNoChains) -> np.ndarray:
        """Everybody's of the ``moving`` chains of a yes/no trait, all starts' [chains, people]."""
        return np.concatenate([moving.predictors(start) for start in range(self.count)])

    def _gather(self, slopes: bool, keep: bool, piece: int, rows: np.ndarray, sums: np.ndarray) -> None:
        """What the starts keep of a piece's ``sums`` over this read [sets, laws, records of the piece]."""
        found = (sums / self._often).reshape(self.count, 2, *sums.shape[1:])
        if keep:
            self._total[:, :, rows] += found[:, :, SUMS.index("mean")]
            self._visits[rows] += 1.0
        if slopes:
            mine = self.trait.own[rows]
            own, rows = found[:, :, len(SUMS) :].compress(mine, axis=3), rows[mine]
            own[:, :, 0] -= np.stack([law(rows).acting for law in self._laws])[:, None]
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
        self, starts: Starts, names: Sequence[str], updates: list[effect_law.Update], explained: Explained | None, rounds: int, share: int, parts: Sequence[Sequence[int]], later: int,
    ) -> None:
        self._starts, self._names, self._updates, self._explained, self._share = starts, names, updates, explained, share
        self._plan = [(part, rounds if part is parts[0] else later) for part in parts]
        self.ways: list[list[dict]] = [[] for _update in updates]
        self._began, self._midway = time.perf_counter(), False

    @property
    def parts(self) -> list[tuple[int, int]]:
        """How many stretches each part has, and how many rounds it gets."""
        return [(len(part), rounds) for part, rounds in self._plan]

    @property
    def seconds(self) -> float:
        return time.perf_counter() - self._began

    def run(self) -> None:
        with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:
            for number, (part, rounds) in enumerate(self._plan):
                # First what a stopped fit left at the end of the part before, which this one goes on from. What it left on the way below had begun, and beginning again changes nothing there.
                self._arrive()
                self._begin(part, rounds)
                if number:
                    self._restart()
                once("the way to the first laws", self._way, whole=True)
                pause()
                for turn in range(rounds):
                    self._arrive()
                    once("round", partial(self._round, turn, pool), whole=True)
                    pause()
            self._arrive()

    def _begin(self, part: Sequence[int], rounds: int) -> None:
        """Laws and chains go on from where they are, for so many ``rounds`` with the stretches of ``part``."""
        self._part, self._sets, self._places = part, self._starts.rounds(self._share, part), {stretch: place for place, stretch in enumerate(part)}
        self._rounds, self._late = rounds, rounds - rounds // 2
        if rounds // 2 < len(self._sets):
            raise ValueError(f"the last {rounds // 2} of the rounds can't move all of {len(self._sets)} sets of pieces")
        # For the time left: the seconds that this part's rounds have read and the pieces that moved in them. The way to the first laws makes the tables and compiles the loops, which no round does again.
        self._spent, self._moved = 0.0, 0
        for update in self._updates:
            update.begin(len(part), rounds)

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
        self._ready(anew=self._part is not self._plan[0][0])
        self._starts.read(self._part)

    def _round(self, turn: int, pool: ThreadPoolExecutor) -> None:
        starts, updates, keep = self._starts, self._updates, turn >= self._late
        if starts.trait.labels is not None and not self._midway and turn in (0, self._late):
            starts.moves(freely=turn < self._late)
        self._ready(anew=True)
        moved = self._part if turn == 0 else self._sets[turn % len(self._sets)]
        places = [self._places[stretch] for stretch in moved]
        began = time.perf_counter()
        starts.read(moved, keep=keep)
        self._spent, self._moved = self._spent + time.perf_counter() - began, self._moved + len(moved)
        if self._explained is not None and keep:
            self._explained.add(starts.explained(), 2 * (turn - self._late) // (self._rounds - self._late))
        gains = each(pool, lambda update, slopes: update.take(places, slopes), updates, starts.slopes(moved, updates[0].pieces))
        if turn % max(self._rounds // _TOLD, 1) == 0 or turn == self._rounds - 1:
            if to_do := (self._rounds - turn - 1) * len(self._part) / len(self._sets):
                left = self._spent * to_do / self._moved
                tell(f"learning how large effects are: round {turn + 1} of {self._rounds}{self._where}, about {spelled(left)} left for these rounds")
            farthest, odds = [None] * len(updates), ""
            if starts.trait.labels is not None:  # a chain that runs away shows here
                farthest, took = [round(float(own), 1) for own in np.abs(starts.explained()).reshape(len(updates), -1).max(axis=1)], starts.took()
                starts.moving.moves_on(f"up to round {turn + 1} of its law")
                odds = f"; the farthest log odds of each start: {', '.join(map(str, farthest))}; its people took {', '.join(f'{share:.0%}' for share in took)} of the steps"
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
    starts: Starts, names: Sequence[str], levels: Sequence[float], columns: int, rounds: int, share: int, seed: int, explained: Explained | None = None, first: int = FIRST, later: int = LATER,
) -> tuple[list[dict], np.ndarray]:
    """What ``effect_law.Update.found`` gives of each law, with the ``way`` there, the ``seconds``, the number of ``rounds`` and the ``parts`` that they were with (``_Rounds.parts``), and the effects' means over the last half of these. Each law begins at a start of
    ``effect_law``, one of the ``names``, with the expected variance of an effect in ``levels``, and has numbers for that many ``columns``. ``explained`` is told of every read whose means are
    kept. ``first``: how many stretches it begins on (``Starts.parts``), and ``later`` how many rounds it gets with each further part. In a fit with a journal the ``starts`` have ``Starts.held`` and ``go_on``."""
    updates = [effect_law.Update(name, level, columns, len(starts.stretches), rounds, seed) for name, level in zip(names, levels, strict=True)]
    on_the_way = _Rounds(starts, names, updates, explained, rounds, share, starts.parts(first), later)
    once("the law's rounds", on_the_way.run, owner=on_the_way, keeps=True)
    with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        found = each(pool, effect_law.Update.found, updates)
    seconds = round(on_the_way.seconds, 1)
    return [{**own, "way": way, "seconds": seconds, "rounds": len(update.by_round), "parts": on_the_way.parts} for own, way, update in zip(found, on_the_way.ways, updates, strict=True)], starts.means()


def _begun(trait: Trait, columns: effect_law.OwnColumns, base: F64Array, count: int, chains: int, passes: int, seed: int) -> Starts | CardStarts:
    """``Starts`` where the fit has its genotypes."""
    if trait.gaussian.array_module is np:
        return Starts(trait, columns, base, count, chains, passes, seed)
    return CardStarts(trait, columns, base, count, chains, passes, passes // _BEFORE, seed)


def under(trait: Trait, law: effect_law.Nodes, *, seed: int) -> Starts | CardStarts:
    """The chains of a trait whose law is given: as many as learn one, after as many reads of all genotypes. A yes/no trait's likelihood is written anew before each but the first."""
    nothing = effect_law.OwnColumns(np.zeros(law.acting.size), np.zeros((law.acting.size, 0)))  # no number of a law is asked for
    side = _begun(trait, nothing, law.log_scale, 1, len(STARTS) * CHAINS, PASSES, seed)
    side.hold([law])
    reads = ROUNDS // SHARE + 1
    for read in range(reads):
        if read:
            side.turn()
        side.read()
    return side


def holding(trait: Trait, columns: effect_law.OwnColumns, base: F64Array, numbers: np.ndarray, *, seed: int) -> Starts | CardStarts:
    """The chains of a measured trait under laws that an earlier fit learned, one for each row of ``numbers``. They have no effects yet: ``posterior_chains.sample_further`` moves them to where that
    fit's ``Stood``."""
    side = _begun(trait, columns, base, len(numbers), CHAINS, PASSES, seed)
    side.hold_at(numbers)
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
    rounds: int = ROUNDS, share: int = SHARE, chains: int = CHAINS, passes: int = PASSES, first: int = FIRST, later: int = LATER,
) -> Learned:
    """The law of the ``trait`` from each of the ``starts``. ``columns`` and ``base`` [records], per standard deviation beyond the covariates, are the law's (``effect_law.nodes_of``); what they say of
    a record that isn't the trait's own changes nothing. ``rounds`` is how many it gets, ``first`` how many pieces of the genome it begins on, and ``later`` how many rounds it gets with each further part."""
    side = _begun(trait, columns, base, len(starts), chains, passes, seed)
    if trait.labels is None:
        explained = Explained(trait.target, len(starts), chains)
    else:
        explained = OnLogOdds(trait.labels, trait.gaussian.adjusted.own, trait.counted, len(starts), chains)
    # The moment's variance is the mean over the trait's own records, a law's level that of a record whose log scale is 0.
    level = trait.expected / float(np.exp(base[trait.own]).mean())
    laws, means = learned(side, starts, [level] * len(starts), columns.shape[1], rounds, share, seed, explained, first, later)
    return Learned(laws, means, side.noise, side, verdict(starts, explained, laws))
