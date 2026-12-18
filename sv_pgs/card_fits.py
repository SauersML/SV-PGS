"""Fits side by side in one sampler on the cards: a read there takes hardly longer for many traits than for one.

Each fit goes its own way, as on the processors: it learns its laws in rounds (``law_learning``), and its chains go on for the posterior (``posterior_chains``). ``CardStarts`` and
``CardChains`` stand there for ``law_learning.Starts`` and ``piece_chains.PieceChains``. What they want of the cards they ask of the fit's source, which has it done for all fits that ask at once
(``side_by_side``). Those that take their places together have one ``_Shared``; they are at the same read then, and it is one for all.

A fit has the same bits whatever stands beside it. Its random numbers go by its own seed, starts, chains and reads, and its chains move at its own reads alone: where one has gone on from a stop and
the others are a round ahead, there are two reads. A fit that ends early leaves its chains standing.

A yes/no trait has one likelihood for all its chains, as there. It is written anew on the cards at the fit's own ``turn`` (``card_log_odds``), and what the others have stays as it is, to the bit.

On several cards each has some of the people (``card_shares``) and draws the pieces of its own stretch of the genome. What is told of all people or records is put together on the host."""
from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from operator import is_
from typing import Any, NamedTuple

import numpy as np

from sv_pgs import effect_law
from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.card_genotypes import Covariates, People
from sv_pgs.card_law import NUMBERS, CardLaws
from sv_pgs.card_log_odds import LogOdds
from sv_pgs.card_sampler import (
    CardSampler,
    LaidOut,
    Likelihoods,
    Own,
    Prior,
    drawn_at_once,
    squares,
)
from sv_pgs.card_shares import Share
from sv_pgs.covariates import covariate_basis
from sv_pgs.memory_broker import to_host
from sv_pgs.piece_sweeps import PIECE
from sv_pgs.posterior_chains import CHAINS
from sv_pgs.side_by_side import BlockWork
from sv_pgs.trait_data import Trait
from sv_pgs.visits import NO_EFFECT


def _equal(one: np.ndarray, other: np.ndarray) -> bool:
    """Arrays of a trait's records are large, and those of different traits soon differ."""
    starts = range(0, len(one), PIECE)
    return one is other or one.shape == other.shape and all(np.array_equal(one[start : start + PIECE], other[start : start + PIECE]) for start in starts)


def _once(arrays: Iterable[np.ndarray]) -> list[np.ndarray]:
    """The ``arrays``, with the first of equal ones in the others' stead: ``CardLaws`` has it on the card once."""
    kept: list[np.ndarray] = []
    for own in arrays:
        kept.append(next((other for other in {id(one): one for one in kept}.values() if _equal(own, other)), own))
    return kept


def _runs(places: Sequence[int]) -> list[slice]:
    """The ``places`` as runs of neighbours."""
    ordered = np.sort(places)
    return [slice(int(run[0]), int(run[-1]) + 1) for run in np.split(ordered, np.flatnonzero(np.diff(ordered) > 1) + 1)]


class _Asked(NamedTuple):
    """A place for a ``trait`` and what else ``CardStarts`` takes."""

    trait: Trait
    columns: effect_law.OwnColumns
    base: F64Array
    count: int
    chains: int
    passes: int
    before: int
    seed: int

    def beside(self, other: _Asked) -> bool:
        """Whether one sampler can have both: two measured traits or two yes/no ones, with the same members, covariates and columns but for the frequency, and all else but the trait. Its people may be others, if as many pieces are drawn at once. The
        covariates are compared as everybody has them, for each trait's own are in the basis of its people."""
        def told(own: _Asked) -> tuple[Any, ...]:
            ties = own.trait.ties
            return ties.group, ties.sign, own.columns.others, to_host(own.trait.gaussian.adjusted.everybody)

        def at_once(own: _Asked) -> int:
            return drawn_at_once(len(own.base), own.trait.people)

        alike = self[3:] == other[3:] and (self.trait.labels is None) == (other.trait.labels is None) and at_once(self) == at_once(other)
        return alike and all(map(_equal, told(self), told(other)))


@dataclass
class _OnCard:
    """What one card has of the fits: the measured traits' ``targets`` and all records' ``squares``, by law, the ``laws``, and the chains: those that learn, until all fits have copied them, and those that
    sample. Of yes/no traits also the log odds that each one's likelihood is written ``about``, for all its laws, and what the records say there."""

    targets: Any
    squares: Any
    laws: CardLaws
    learning: CardSampler | None
    about: LogOdds | None
    likelihoods: Likelihoods | None
    sampling: CardSampler | None = None
    means: Any = None
    """Of the reads that are kept, from the first one, while there are chains that learn [1][kept record][set]. No fit keeps any."""
    given: tuple[list[_Laws], Prior] | None = None
    """The last laws that were given and what is drawn from under them. That has the ``squares`` and ``likelihoods`` of this card in it, so these are only ever changed in place."""


class _Laws(NamedTuple):
    """A fit's laws: their ``numbers``, or as they were ``given``."""

    numbers: tuple[F64Array, ...] = ()
    given: tuple[effect_law.Nodes, ...] = ()


class _Read(NamedTuple):
    """A read under a fit's ``laws`` at its ``noise`` [law]. The first layout's ``groups`` move, and the effects' means count if it ``keeps`` them."""

    laws: _Laws
    noise: F64Array
    groups: tuple[int, ...]
    keeps: bool


class _Shared:
    """The chains of the fits that ``asked`` together, on all cards of their ``source``. Every call is for some of these, by their ``places``, with an argument of each, and gives an answer to each.

    What goes wrong with one call is told to all that ask from then on: nobody knows where the chains stand."""

    broken: Exception | None = None

    def __init__(self, source: Any, asked: Sequence[_Asked]) -> None:
        first, cupy = asked[0], source.array_module
        ties, count, each, self._count = first.trait.ties, first.count, first.chains, first.count
        given = np.asarray(to_host(first.trait.gaussian.adjusted.everybody), dtype=np.float64)

        def widened(values: np.ndarray) -> np.ndarray:
            """With as many columns whoever is among the traits: some people's covariates can span less."""
            return np.pad(values, ((0, 0), (0, given.shape[1] - values.shape[1])))

        everybody, *adjusted = _once(widened(own) for own in (covariate_basis(given).columns, *(to_host(one.trait.gaussian.covariates) for one in asked)))
        self._cupy, self._asked = cupy, asked
        counted = min(one.trait.people for one in asked)
        self.laid = LaidOut(cupy, source.held_records(), ties.group, ties.sign, everybody, len(asked) * max(count * each, CHAINS), counted)
        self._law, chain = np.divmod(np.arange(len(asked) * count * each), each)
        self._learning: list[_Laws | None] = [None] * len(asked)
        self._sampling: list[_Laws | None] = [None] * len(asked)
        self._noise, sets = np.ones((len(asked), count)), 2 * self._law + 2 * chain // each
        self._still_learn = set(range(len(asked)))

        def by_law(values: Callable[[_Asked], np.ndarray]) -> list[np.ndarray]:
            return [found for found in _once(map(values, asked)) for _start in range(count)]

        records, laws = first.base.size, len(asked) * count
        self._yes_no = first.trait.labels is not None
        labels = np.stack([np.where(one.trait.counted, one.trait.labels, np.nan) for one in asked]) if self._yes_no else None
        frequencies, own_records = by_law(lambda one: one.columns.frequency), by_law(lambda one: one.trait.own)
        bases = by_law(lambda one: np.where(one.trait.own, one.base - np.log(one.trait.left), NO_EFFECT))

        def seated(share: Share) -> _OnCard:
            of_everybody, layouts = self.laid.on_card[share.number]
            placed = {id(own): of_everybody if own is everybody else Covariates(cupy, share.placed(cupy, own.T)) for own in adjusted}
            covariates = [placed[id(own)] for own in adjusted for _start in range(count)]

            def of_people(values: Callable[[Trait], np.ndarray]) -> Any:
                return share.placed(cupy, np.repeat(np.stack([values(one.trait) for one in asked]), count, axis=0))

            targets = about = told = None
            if labels is not None:
                about, told = LogOdds(cupy, [placed[id(own)] for own in adjusted], labels, share, np.stack([one.trait.outside for one in asked])), Likelihoods.of(cupy, records, laws)
                weights, without = cupy.repeat(about.weights, count, axis=0), about.pull[cupy.asarray(self._law // count)]
                weighed = cupy.empty((records, laws), dtype=np.float32)
            else:
                weights, targets = of_people(lambda trait: trait.weights), of_people(lambda trait: trait.root * trait.target)
                without = targets[cupy.asarray(self._law)]
                weighed = cupy.repeat(cupy.asarray(np.stack([one.trait.squares for one in asked], axis=1), dtype=np.float32), count, axis=1)
            learning = CardSampler(
                cupy, layouts, People(cupy, covariates, weights, without, self._law, share), None, cupy.zeros((records, self._law.size), dtype=np.float32),
                names=np.column_stack([self._law % count, chain]), sets=sets, passes=first.passes, seed=first.seed, before=first.before, numbers=NUMBERS,
            )
            of_laws = CardLaws(cupy, first.columns.others, frequencies, bases, own_records, layouts[0], self._law, sets, first.passes)
            card = _OnCard(targets, weighed, of_laws, learning, about, told)
            if about is not None:
                self._written(card, slice(0, len(asked)), learning.effect[:, :0])
            return card

        self._cards = self.laid.shares.run(seated)

    @cached_property
    def pieces(self) -> list[I64Array]:
        """The members of each piece of the first layout, by its number."""
        layout = self.laid.on_card[0][1][0]
        within = {
            piece: members[start:stop]
            for pieces, members, group in zip(layout.pieces, layout.numbers, layout.genotypes.groups, strict=True)
            for piece, start, stop in zip(pieces, group.starts[:-1], group.starts[1:], strict=True)
        }
        return [within[piece] for piece in range(len(within))]

    @property
    def groups(self) -> list[list[int]]:
        """The numbers of the pieces in each group that is drawn at once."""
        return [list(group) for group in self.laid.on_card[0][1][0].pieces]

    def rounds(self, share: int) -> list[range]:
        return self._cards[0].learning.rounds(share)

    def _on_each(self, work: Callable[[_OnCard, Share], Any]) -> list[Any]:
        return self.laid.shares.run(lambda share: work(self._cards[share.number], share))

    def _learns(self, place: int) -> Own:
        each = self._law.size // len(self._asked)
        return Own(slice(place * each, (place + 1) * each), slice(2 * self._count * place, 2 * self._count * (place + 1)))

    def _samples(self, place: int) -> Own:
        return Own(slice(place * CHAINS, (place + 1) * CHAINS), slice(2 * place, 2 * place + 2))

    def _moving(self, places: Sequence[int], chains: int) -> BoolArray:
        return np.repeat(np.isin(np.arange(len(self._asked)), places), chains)

    def _written(self, card: _OnCard, traits: slice, effects: Any) -> None:
        """The likelihoods of a run of yes/no traits are about other log odds now, with the mean of each trait's ``effects`` [record][column] in them: the people have other weights, and the records
        say something else."""
        cupy, count, sampler, about = self._cupy, self._count, card.learning or card.sampling, card.about.only(traits)
        state, laws = sampler.state, slice(count * traits.start, count * traits.stop)
        state.weights[laws] = cupy.repeat(about.weights, count, axis=0)
        state.weigh(cupy, laws)
        people = state.only(cupy, range(laws.start, laws.stop, count))
        found = squares(cupy, sampler.layouts[0], people)
        card.squares[:, laws] = cupy.repeat(found, count, axis=1)
        card.likelihoods.tell(cupy, sampler.layouts[0], people, found, about, effects, laws)
        for own in filter(None, (card.learning, card.sampling)):
            own.weighed()

    def turn(self, places: Sequence[int], _nothing: Sequence[None]) -> list[None]:
        """The likelihood of each of these yes/no traits is written anew, about the mean log odds of its chains that learn, which keep their effects."""
        def on(card: _OnCard, _share: Share) -> None:
            for traits in _runs(places):
                columns = slice(self._learns(traits.start).columns.start, self._learns(traits.stop).columns.start)
                card.about.only(traits).turn(card.learning.state.residuals[columns])
                self._written(card, traits, card.learning.effect[:, columns])

        self._on_each(on)
        return [None] * len(places)

    def learn(self, places: Sequence[int], reads: Sequence[_Read]) -> list[tuple[F64Array, dict[int, list[F64Array]]]]:
        """Each fit's new noise [law], what its chains leave on average, and by piece the slopes of each law."""
        found = {}
        for own, read in zip(places, reads, strict=True):
            self._learning[own], self._noise[own] = read.laws, read.noise
        for part in dict.fromkeys((read.groups, read.keeps) for read in reads):
            found |= self._learned([own for own, read in zip(places, reads, strict=True) if (read.groups, read.keeps) == part], *part)
        return [found[own] for own in places]

    def _learned(self, places: Sequence[int], groups: tuple[int, ...], keeps: bool) -> dict[int, tuple[F64Array, dict[int, list[F64Array]]]]:
        noise, moves = np.repeat(self._noise.ravel(), self._asked[0].chains), self._moving(places, self._law.size // len(self._asked))
        learns = bool(self._learning[places[0]].numbers)

        def read(card: _OnCard, share: Share) -> tuple[np.ndarray | None, dict[int, list[list[F64Array]]]]:
            sampler, layout = card.learning, card.learning.layouts[0]
            sampler.prior = self._prior(card, self._learning)
            if keeps and card.means is None:
                card.means = self._cupy.zeros((1, layout.kept.size, 2 * self._count * len(self._asked)), dtype=np.float32)

            def gather(_layout: Any, group: int, laws: Any) -> None:
                if learns:
                    card.laws.gather(layout, group, laws)
                if keeps:
                    sampler.add_up(layout, group, laws, card.means)

            sampler.read(noise, groups, gather, moves)
            drawn = [piece for group in groups for piece in layout.pieces[group][layout.own[group]]]
            slopes = card.laws.slopes(drawn) if drawn and learns else []
            left = None if self._yes_no else sampler.measured(card.targets)[0]
            return left, {piece: [of_law[at] for of_law in slopes] for at, piece in enumerate(drawn if slopes else [])}

        found = self._on_each(read)
        slopes = {piece: own for _left, of_card in found for piece, own in of_card.items()}
        if (left := found[0][0]) is not None:  # a yes/no trait's noise stays 1
            for own, of_fit in zip(places, left.reshape(len(self._asked), self._count, -1)[list(places)].mean(axis=2), strict=True):
                self._noise[own] = of_fit / self._asked[own].trait.degrees
        return {own: (self._noise[own].copy(), {piece: of_law[own * self._count : (own + 1) * self._count] for piece, of_law in slopes.items()}) for own in places}

    def _prior(self, card: _OnCard, of_fits: Sequence[_Laws | None]) -> Prior:
        """What all chains draw from. A fit that hasn't told its laws yet doesn't move, and another's stand in for them."""
        some = next(own for own in of_fits if own is not None)
        held = [own or some for own in of_fits]
        if some.numbers:
            return card.laws.at(np.concatenate([np.stack(own.numbers) for own in held]), card.squares, card.likelihoods)
        if card.given is not None and all(map(is_, card.given[0], held)):
            return card.given[1]
        cupy, laws, traits = self._cupy, [law for own in held for law in own.given], [one.trait for one in self._asked for _start in range(self._count)]
        most = max(law.log_weight.size for law in laws)

        def of_nodes(values: Callable[[effect_law.Nodes], np.ndarray]) -> Any:
            """[law][...][node], with a weight of 0 for the nodes past a law's last."""
            found = [np.asarray(values(law), dtype=np.float32) for law in laws]
            return cupy.asarray(np.stack([np.pad(own, [(0, 0)] * (own.ndim - 1) + [(0, most - own.shape[-1])]) for own in found]))

        def of_records(values: Sequence[np.ndarray]) -> Any:
            return cupy.asarray(np.stack(values, axis=1), dtype=np.float32)

        scales = [np.where(trait.own, law.log_scale - np.log(trait.left), NO_EFFECT) for law, trait in zip(laws, traits, strict=True)]
        card.given = held, Prior(
            card.squares, of_records(scales), cupy.zeros(len(scales[0]), dtype=np.int32),
            of_nodes(lambda law: np.exp(law.log_weight)[None]), of_nodes(lambda law: np.exp(law.log_variance)), of_records([law.acting for law in laws]),
            of_nodes(lambda law: law.acts), of_nodes(lambda law: law.rates), of_nodes(lambda law: law.stretches), card.likelihoods,
        )
        return card.given[1]

    def _residuals(self, own: Own) -> np.ndarray:
        """[column][person] of everybody."""
        return np.concatenate(self._on_each(lambda card, share: to_host(card.learning.state.residuals[own.columns, : len(share.people)])), axis=1)

    def _about(self, place: int) -> np.ndarray:
        """[``card_log_odds.KEPT``][1][person] of everybody."""
        return np.concatenate(self._on_each(lambda card, _share: card.about.only(slice(place, place + 1)).held()), axis=2)

    def explained(self, places: Sequence[int], _nothing: Sequence[None]) -> list[np.ndarray]:
        """Everybody's residuals, or log odds for a yes/no trait [column][person]."""
        def told(own: int) -> np.ndarray:
            residuals = self._residuals(self._learns(own))
            if not self._yes_no:
                return residuals
            predictor, weights, pull = self._about(own)
            return predictor + np.divide(pull - residuals, weights, out=np.zeros_like(residuals), where=weights > 0.0)

        return [told(own) for own in places]

    def means(self, places: Sequence[int], _nothing: Sequence[None]) -> list[np.ndarray]:
        """The sums of the means [set][record] over the chains and passes of the reads that were kept since the last call."""
        def told(own: int) -> np.ndarray:
            sets = self._learns(own).sets

            def of_card(card: _OnCard, _share: Share) -> np.ndarray:
                found = to_host(card.means[0, :, sets]).T
                card.means[:, :, sets] = 0.0
                return found

            return self.laid.together(self._on_each(of_card))

        return [told(own) for own in places]

    def held(self, places: Sequence[int], sampling: Sequence[bool]) -> list[dict[str, np.ndarray]]:
        """All that a fit's chains need to go on from elsewhere, on however many cards."""
        def of(own: int, samples: bool) -> dict[str, np.ndarray]:
            parts = self._on_each(lambda card, _share: card.sampling.held(self._samples(own)) if samples else card.learning.held(self._learns(own)))
            whole = {"residuals": np.concatenate([part["residuals"] for part in parts], axis=1)}
            if (told := self._cards[0].likelihoods) is not None:
                whole |= {"about": self._about(own), "variance": self._cards[0].about.variance[[own]], "farthest": np.array([told.reach[own * self._count], told.gain[own * self._count]])}
            return parts[0] | whole | ({"sums": self.laid.together([part["sums"] for part in parts])} if "sums" in parts[0] else {})

        return [of(own, samples) for own, samples in zip(places, sampling, strict=True)]

    def go_on(self, places: Sequence[int], held: Sequence[tuple[bool, Mapping[str, np.ndarray]]]) -> list[None]:
        """From what chains that sampled or learned ``held``."""
        def on(card: _OnCard, _share: Share) -> None:
            for own, (samples, chains) in zip(places, held, strict=True):
                if card.about is not None:
                    traits, laws = slice(own, own + 1), slice(own * self._count, (own + 1) * self._count)
                    card.about.only(traits).go_on(chains["about"], chains["variance"])
                    self._written(card, traits, (card.learning or card.sampling).effect[:, :0])
                    card.likelihoods.reach[laws], card.likelihoods.gain[laws] = chains["farthest"]
                if samples:
                    card.sampling.go_on(chains, self._samples(own))
                    continue
                card.learning.go_on(chains, self._learns(own))

        self._on_each(on)
        return [None] * len(places)

    def copy(self, places: Sequence[int], asked: Sequence[tuple[_Laws, int]]) -> list[None]:
        """The chains that sample begin where those stand that have learned, ``CHAINS`` of each fit, as ``law_learning.Starts.copied`` has it: under these laws, with so many passes."""
        cupy, count, each = self._cupy, self._count, self._asked[0].chains
        copies, rest = divmod(CHAINS, count * each)
        if not copies or rest:
            raise ValueError(f"{CHAINS} chains aren't as many copies of each of {count * each}")
        place, chain = np.divmod(np.arange(len(self._asked) * CHAINS), CHAINS)
        start, number = np.divmod(chain // copies, each)
        names, origin = np.column_stack([start, each + copies * number + chain % copies]), place * count * each + chain // copies

        self._still_learn -= set(places)

        def on(card: _OnCard, _share: Share) -> None:
            learning = card.learning
            if card.sampling is None:
                state = learning.state.beside(cupy, count * place + start)
                card.sampling = CardSampler(
                    cupy, learning.layouts, state, None, cupy.zeros((learning.effect.shape[0], place.size), dtype=np.float32), names=names, sets=2 * place + 2 * number // each,
                    passes=asked[0][1], seed=self._asked[0].seed,
                )
            for own in places:
                columns = self._samples(own).columns
                taken = cupy.asarray(origin[columns])
                card.sampling.effect[:, columns] = learning.effect[:, taken]
                card.sampling.state.residuals[columns] = learning.state.residuals[taken]
            if not self._still_learn:
                card.learning = card.means = None

        for own, (laws, _passes) in zip(places, asked, strict=True):
            self._sampling[own] = laws
        self._on_each(on)
        return [None] * len(places)

    def sizes(self, place: int) -> np.ndarray:
        return self._cards[0].sampling.sizes[self._samples(place).columns]

    def sample(self, places: Sequence[int], noises: Sequence[np.ndarray]) -> list[None]:
        noise = np.ones(len(self._asked) * CHAINS)
        for own, values in zip(places, noises, strict=True):
            noise[self._samples(own).columns] = values
        turns = [int(self._cards[0].sampling.reads[own * CHAINS]) % 2 for own in places]
        for turn in dict.fromkeys(turns):
            moves = self._moving([own for own, at in zip(places, turns, strict=True) if at == turn], CHAINS)

            def read(card: _OnCard, _share: Share) -> None:
                card.sampling.prior = self._prior(card, self._sampling)
                card.sampling.read(noise, moves=moves)

            self._on_each(read)
        return [None] * len(places)

    def measured(self, places: Sequence[int], _nothing: Sequence[None]) -> list[np.ndarray]:
        found = self._on_each(lambda card, _share: card.sampling.measured(card.targets))[0]
        return [found[:, self._samples(own).columns] for own in places]

    def resize(self, places: Sequence[int], factors: Sequence[np.ndarray]) -> list[None]:
        every = np.ones(len(self._asked) * CHAINS)
        for own, values in zip(places, factors, strict=True):
            every[self._samples(own).columns] = values
        self._on_each(lambda card, _share: card.sampling.resize(every, card.targets))
        return [None] * len(places)

    def restart(self, places: Sequence[int], _nothing: Sequence[None]) -> list[None]:
        self._on_each(lambda card, _share: [card.sampling.restart(self._samples(own)) for own in places])
        return [None] * len(places)

    def averages(self, places: Sequence[int], _nothing: Sequence[None]) -> list[np.ndarray]:
        return [self.laid.together(self._on_each(lambda card, _share: card.sampling.averages(self._samples(own)))) for own in places]

    def _of_effects(self, places: Sequence[int], what: Callable[[CardSampler, Own], np.ndarray]) -> list[np.ndarray]:
        """Every card has all effects, and the first one tells them."""
        return self._on_each(lambda card, share: [what(card.sampling, self._samples(own)) for own in places] if share.number == 0 else [])[0]

    def states(self, places: Sequence[int], _nothing: Sequence[None]) -> list[np.ndarray]:
        return self._of_effects(places, CardSampler.states)

    def above(self, places: Sequence[int], _nothing: Sequence[None]) -> list[np.ndarray]:
        return self._of_effects(places, CardSampler.above)


def _seated(source: Any, asked: list[_Asked]) -> BlockWork:
    """The places of fits that begin together: each one's ``_Shared`` and its number there."""

    def answers() -> list[tuple[_Shared, int]]:
        found, left = {}, list(range(len(asked)))
        while left:
            together = [own for own in left if asked[left[0]].beside(asked[own])]
            shared = _Shared(source, [asked[own] for own in together])
            found |= {own: (shared, place) for place, own in enumerate(together)}
            left = [own for own in left if own not in found]
        return [found[own] for own in range(len(asked))]

    return BlockWork(answers=answers)


def _called(_source: Any, calls: list[tuple[_Shared, str, int, Any]]) -> BlockWork:
    """The answers of each call's ``_Shared``, one method after the other and each once for all that call it. An error is an answer, too: raised here, all would be asked for again."""

    def answers() -> list[Any]:
        found = {}
        for shared, name in dict.fromkeys(call[:2] for call in calls):
            own = [at for at, call in enumerate(calls) if call[0] is shared and call[1] == name]
            try:
                told = [shared.broken] * len(own) if shared.broken else getattr(shared, name)([calls[at][2] for at in own], [calls[at][3] for at in own])
            except Exception as error:
                shared.broken = error.with_traceback(None)  # which would hold on to what filled the card
                told = [shared.broken] * len(own)
            found |= dict(zip(own, told, strict=True))
        return [found[at] for at in range(len(calls))]

    return BlockWork(answers=answers)


class _Fit:
    """A fit's place."""

    def __init__(self, source: Any, shared: _Shared, place: int) -> None:
        self._source, self._shared, self._place = source, shared, place

    def _call(self, name: str, argument: Any = None, last: bool = False) -> Any:
        """``last``: a read waits for the others, who may still be at what comes before it."""
        found = self._source.together(_called, (self._shared, name, self._place, argument), last=last)
        if isinstance(found, Exception):
            raise found
        return found


class CardStarts(_Fit):
    """``law_learning.Starts`` of a trait whose genotypes are on cards. Its stretches are the pieces of the cards' first layout, and only that one is read."""

    def __init__(self, trait: Trait, columns: effect_law.OwnColumns, base: F64Array, count: int, chains: int, passes: int, before: int, seed: int) -> None:
        source = trait.gaussian.source
        super().__init__(source, *source.together(_seated, _Asked(trait, columns, base, count, chains, passes, before, seed), last=True))
        self.trait, self.count, self._columns, self._base, self._laws = trait, count, columns, base, _Laws()
        self.noise, self.seconds, self._often = np.full(count, trait.noise), 0.0, passes * chains // 2
        self._visits: F64Array | None = None
        self._chains = count * chains
        own = {piece: members[trait.own[members]] for piece, members in enumerate(self._shared.pieces) if trait.own[members].any()}
        self._pieces, self.stretches = list(own), list(own.values())
        self._slopes: dict[int, list[F64Array]] = {}
        self._nodes: Sequence[effect_law.Nodes] = ()
        self._parts = effect_law.pieces_of(len(self.stretches))
        self._sets: dict[tuple[int, ...], tuple[int, ...]] = {tuple(range(len(self.stretches))): tuple(range(len(self._shared.groups)))}

    @property
    def laws(self) -> Sequence[effect_law.Nodes]:
        """On the host, made when they are asked for: while they are learned nobody does."""
        self._nodes = self._nodes or self._laws.given or [effect_law.nodes_of(own, self._columns, self._base) for own in self._laws.numbers]
        return self._nodes

    def turn(self) -> None:
        """The likelihood of a measured trait is the same about any effects."""
        if self.trait.labels is not None:
            began = time.perf_counter()
            self._call("turn", last=True)
            self.seconds += time.perf_counter() - began

    def hold(self, laws: Sequence[effect_law.Nodes]) -> None:
        self._laws, self._nodes = _Laws(given=tuple(laws)), ()

    def hold_at(self, numbers: Sequence[F64Array]) -> None:
        self._laws, self._nodes = _Laws(numbers=tuple(np.array(own) for own in numbers)), ()

    def parts(self, _first: int) -> list[Sequence[int]]:
        """A law is learned from all stretches at once."""
        return [range(len(self.stretches))]

    def rounds(self, share: int, _part: Sequence[int]) -> list[list[int]]:
        """The stretches in ``share`` sets, or as many as there are groups that are drawn at once."""
        found, at = [], {piece: number for number, piece in enumerate(self._pieces)}
        for groups in self._shared.rounds(share):
            found.append([at[piece] for group in groups for piece in self._shared.groups[group] if piece in at])
            self._sets[tuple(found[-1])] = tuple(groups)
        return found

    def read(self, stretches: Sequence[int] | None = None, keep: bool = False) -> None:
        began, moved = time.perf_counter(), range(len(self.stretches)) if stretches is None else stretches
        groups = self._sets[tuple(moved)]
        self.noise, self._slopes = self._call("learn", _Read(self._laws, self.noise, groups, keep), last=True)
        self.trait.gaussian.count.note(self._chains, "learning")
        self.seconds += time.perf_counter() - began
        if keep:
            self._visits = np.zeros(self.trait.own.size) if self._visits is None else self._visits
            self._visits[np.concatenate([self._shared.pieces[piece] for group in groups for piece in self._shared.groups[group]])] += 1.0

    def explained(self) -> np.ndarray:
        return self._call("explained")

    def slopes(self, moved: Sequence[int], parts: int) -> list[list[F64Array]]:
        if parts != self._parts:
            raise ValueError(f"the slopes were added up in {self._parts} parts a stretch, not {parts}")
        return [[self._slopes[self._pieces[at]][start] for at in moved] for start in range(self.count)]

    def means(self) -> np.ndarray:
        found = self._call("means").reshape(self.count, 2, -1) / (self._often * np.where(self.trait.own, self._visits, 1.0))
        self._visits = None
        return found

    def copied(self, chains: int, passes: int) -> CardChains:
        if chains != CHAINS:
            raise ValueError(f"the cards have room for {CHAINS} chains of a fit, not {chains}")
        self._call("copy", (self._laws, passes))
        return CardChains(self._source, self._shared, self._place)

    def held(self) -> dict[str, Any]:
        return {"chains": self._call("held", False), "noise": self.noise, "seconds": self.seconds}

    def go_on(self, chains: Mapping[str, np.ndarray], noise: np.ndarray, seconds: float) -> None:
        self._call("go_on", (False, chains))
        self.noise, self.seconds = np.array(noise), seconds


class CardChains(_Fit):
    """``PieceChains`` of a fit that has learned its laws on cards. Where these take ``targets`` they go by those that the cards have."""

    model_count = CHAINS

    @property
    def sizes(self) -> np.ndarray:
        return self._shared.sizes(self._place)

    def read(self, noise: np.ndarray) -> None:
        self._call("sample", noise, last=True)

    def measured(self, _targets: Sequence[np.ndarray]) -> np.ndarray:
        return self._call("measured")

    def resize(self, factors: np.ndarray, _targets: Sequence[np.ndarray]) -> None:
        self._call("resize", factors)

    def restart(self) -> None:
        self._call("restart")

    def averages(self) -> np.ndarray:
        return self._call("averages").astype(np.float64)

    last_averages = averages

    def states(self) -> np.ndarray:
        return self._call("states")

    def above(self) -> np.ndarray:
        return self._call("above")

    def held(self) -> dict[str, np.ndarray]:
        return self._call("held", True)

    def go_on(self, **chains: np.ndarray) -> None:
        self._call("go_on", (True, chains))
