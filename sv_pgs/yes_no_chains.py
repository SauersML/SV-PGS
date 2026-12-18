"""Samples from the posterior of yes/no traits' effects: the chains of ``piece_chains``, but for what their people have to say.

A record's effect on a yes/no trait is drawn from the likelihood that it has by itself (``yes_no_terms``), at a noise of 1. What it is written about moves with the chains (``write_about``). That is right about
those log odds alone, so what a chain draws at a piece is a proposal: its people's own likelihood takes all of it or leaves it (``yes_no_people.move_if``), and the covariates' coefficients are drawn from that
before every read. So a chain has the posterior of the people's likelihood wherever its own is written about; if that is far from where it stands, it stays where it is more often."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future
from functools import cached_property
from typing import Any, NamedTuple

import numba
import numpy as np
from scipy.special import bdtr

from sv_pgs.host_kernels import launch
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.piece_chains import Gather, Model, PieceChains, _Common, _keys, _Lies
from sv_pgs.piece_sweeps import PIECE, Pieces, _Genotypes, genotypes_among
from sv_pgs.visits import SUMS, Laws, links
from sv_pgs.yes_no_people import Adjusting, People, led_now, move_if, slopes_there
from sv_pgs.yes_no_terms import Asked, Grown, Reference, _weak_prior, as_they_grow, terms_of
from sv_pgs.yes_no_visits import OWN_TERMS, draw, lead, look, own_numbers, shared_by_chains

OWN_TABLES = False

_FEW, _MOST = 0.25, 0.75
"""A piece is taken in twice as many parts where a yes/no trait's people take fewer of its steps than the first, and in half as many where more than the second: chosen by hand, half of them about being what moves a chain the
farthest for its time."""

_STUCK = 0.05
"""A yes/no trait's people take a smaller share of a chain's steps only where its likelihood is written about something else than the chain is at. Then it stands still, and what it says isn't the posterior."""

_BY_CHANCE = 1e-4
"""How seldom a chain that takes ``_FEW`` of its steps may have taken as few of those it was asked for as one that is said to stand still."""

_SMALLEST = 8
"""The members of a part, at least. With so few of them a likelihood written about other log odds is off by what these few do to each other alone."""


def _bars(streams: np.ndarray, number: int) -> np.ndarray:
    """The log of a uniform number for each chain at the piece ``number``, beside its ``_keys`` there, which have 32 bits."""
    return np.log((_keys(~streams, number) + 0.5) / 2.0**32)


def yes_no_bytes(chains: int, members: int, samples: int, nodes: int, numbers: int = 0) -> int:
    """The host's bytes of ``chains`` of one yes/no trait, counted as ``chains_bytes`` has them. Each holds its effects and of every person its residual, in a read also the weight, image, carried residual and the slope of
    its people in single precision and, as it begins or ends, the residual once more; and what it finds at a piece, moving or not, also for ``numbers`` of the law. The trait has the place that its likelihood is written
    about at each member, and each processor what eight chains are told of a piece."""
    single, double, piece = np.dtype(np.float32).itemsize, np.dtype(np.float64).itemsize, min(PIECE, members)
    of_people = single * len(("weight", "image", "carried", "slope of its people")) + double * len(("residual", "weighted by person"))
    at_piece = double * (len(SUMS) + numbers + len(("square", "step", "effect")))
    return (chains + 1) * single * members + chains * (of_people * samples + at_piece * piece) + min(chains, numba.get_num_threads()) * single * own_numbers(nodes, numbers) * piece


def own_terms_bytes(members: int) -> int:
    """The host's bytes of the likelihoods that a yes/no trait's records have by themselves, their squares among them, and of who has said its own."""
    return members * (np.dtype(np.float32).itemsize * len(OWN_TERMS) + np.dtype(np.float64).itemsize + np.dtype(bool).itemsize)


class _Told(NamedTuple):
    """What the draws of the chains of ``fits`` go by at some ``members``: the yes/no traits' ``terms`` by the place of the trait, the ``laws`` there, and by chain the ``effect`` and the ``squares`` [chains, members]."""

    terms: dict[int, np.ndarray]
    laws: Laws
    effect: np.ndarray
    squares: np.ndarray

    @classmethod
    def at(cls, fits: Sequence[YesNoChains], common: _Common, members: np.ndarray) -> _Told:
        terms = {at: fit._own[trait][:, members] for at, (fit, trait) in enumerate((fit, trait) for fit in fits for trait in fit.laws) if trait in fit._own}
        laws = Laws(*common.laid, *map(np.stack, zip(*(law.at(members) for fit in fits for law in fit.laws.values()))))
        return cls(terms, laws, np.concatenate([fit.effect.take(members, axis=1) for fit in fits]), np.stack([values[members] for fit in fits for values in fit._squares])[common.owner])


def _drawn(
    fits: Sequence[YesNoChains], common: _Common, members: np.ndarray, place: int, lies: _Lies, linked: Sequence[np.ndarray], partners: Sequence[np.ndarray], record: np.ndarray, slopes: np.ndarray,
    beyond: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The passes of every chain of the ``fits`` over the ``members`` of a piece or a part of it: their effects and how far each went [chains, members], and what the written likelihood gained by that (``draw``).
    ``slopes`` [records, chains]: the products of their ``record`` s at the place that the chains are ``beyond`` [chains, members] (``slopes_there``). ``place``: what their random numbers there go by. ``linked`` and
    ``partners`` are those of ``links``, by set of people."""
    first, told = fits[0], _Told.at(fits, common, members)
    effect, steps, signs = told.effect, told.effect.astype(np.float64), first._sign[members]
    keys, ends, products, risen = np.concatenate([_keys(fit._streams, place) for fit in fits]), np.cumsum([0, *map(len, linked)]), np.empty_like(slopes), np.empty(len(effect))
    launch(lead, slopes, products, record, signs, lies.tables, common.among, lies.loads, common.lanes, lies.left, common.owner, common.covered, told.squares, beyond)
    for tasks, likelihoods in shared_by_chains(told.terms, told.squares, told.laws, common.owner, common.sizes, products, slopes, record, signs, effect):
        launch(
            draw, tasks, products, slopes, record, signs, lies.tables, common.among, lies.loads, common.lanes, lies.left, np.concatenate(linked), ends, np.stack(partners), told.laws, likelihoods, common.owner,
            common.covered, common.sizes, told.squares, first._passes, keys, effect, steps, risen,
        )
        del likelihoods
    return effect, steps, risen


def _seen(fits: Sequence[YesNoChains], common: _Common, members: np.ndarray, record: np.ndarray, slopes: np.ndarray) -> np.ndarray:
    """What ``piece_chains._drawn`` has as sums: from where the people have let each chain go, with the ``slopes`` [records, chains] of their log likelihood there (``look``). It counts for as many visits as it has
    passes."""
    first, told, signs = fits[0], _Told.at(fits, common, members), fits[0]._sign[members]
    found = np.empty((len(told.effect), len(SUMS) + first._numbers, members.size))
    for tasks, likelihoods in shared_by_chains(told.terms, told.squares, told.laws, common.owner, common.sizes, slopes, slopes, record, signs, told.effect):
        launch(look, tasks, slopes, record, signs, told.laws, likelihoods, common.owner, common.sizes, told.squares, told.effect, found)
        del likelihoods
    found *= first._passes
    return found


class _YesNoSet:
    """The chains of ``fits``, one or several, as one set for a read that all of them have begun, as ``piece_chains``' own set has those of measured traits. A piece is done before the next one begins: whether its steps are taken
    decides what the next one's are drawn from."""

    def __init__(self, fits: Sequence[YesNoChains]) -> None:
        self._fits, self._commons = list(fits), dict[tuple[int, ...], _Common]()
        models, ends = [model for fit in fits for model in fit.models], np.cumsum([0, *(fit.model_count for fit in fits)]).tolist()
        owner = np.concatenate([fit._owner + before for fit, before in zip(fits, np.cumsum([0, *(len(fit.models) for fit in fits)]))])
        counts = np.array([model.adjusted.columns.size for model in models], dtype=np.int64)
        owns, factors = np.full((len(models), int(counts.max())), -1, dtype=np.int64), np.zeros((len(models), int(counts.max()), int(counts.max())))
        for model, count, own, factor in zip(models, counts, owns, factors):
            own[:count], factor[:count, :count] = model.adjusted.columns, model.factor
        self._chains, self._owns, self._counts, self._factors = [np.arange(*own) for own in zip(ends, ends[1:])], owns[owner], counts[owner], factors[owner]
        self._weights = np.square(np.column_stack([model.root for model in models])).astype(np.float32).take(owner, axis=1)
        self._carried = np.empty_like(self._weights)
        for fit, own in zip(fits, self._chains):
            fit._laid_into(self._carried[:, own[0] : own[-1] + 1])
        self._image = np.zeros(self._carried.shape, dtype=np.float32)  # after what laying out takes, which is gone
        self._people = self._people_of(fits, owns.shape[1])
        self.taking: Future[None] = Future()
        """The last piece that moved, on its way to its fits (``piece_chains.one_read``): here it is there at once."""
        self.taking.set_result(None)

    def _people_of(self, fits: Sequence[YesNoChains], places: int) -> People:
        of, said, weak, beside = np.empty(self._carried.shape[1], dtype=np.int64), [], [], np.zeros((places, self._carried.shape[1]))
        for fit, chains in zip(fits, self._chains):
            for trait, reference in fit._about.items():
                (place, its), counted = fit._chains_of(trait), reference.weights > 0.0
                of[chains[its]], labels = len(said), fit.models[place].labels
                own = np.stack([np.where(counted, 2.0 * labels - 1.0, 0.0), reference.weights * reference.predictor + reference.pull, np.divide(1.0, reference.weights, out=np.zeros(labels.size), where=counted)])
                said.append(own.astype(np.float32))
                weak.append(_weak_prior(labels[counted]))
                beside[: fit.beside[trait].shape[1], chains[its]] = fit.beside[trait].T
        people = People(np.stack(said, axis=2).transpose(1, 2, 0).copy(), np.array(weak, dtype=np.float32), of, beside, np.zeros_like(beside), np.empty((len(self._image), 0), dtype=np.float32))
        everyone = np.arange(of.size)
        people.led[:] = led_now(self._image, self._carried, self._weights, self._adjusting(everyone), people.of_chains(everyone))
        for fit, chains in zip(fits, self._chains):
            for trait, own in fit.beside.items():
                its = chains[fit._chains_of(trait)[1]]
                if trait in fit.led:  # from before a read broke off, to the bit
                    people.led[: own.shape[1], its] = fit.led[trait].T
                fit.led[trait] = people.led[: own.shape[1], its].T.copy()
        return people

    @staticmethod
    def _columns(own: np.ndarray, chains: np.ndarray) -> np.ndarray:
        """These columns of an array beside each other, itself where that is all of them."""
        return own if chains.size == own.shape[1] else np.ascontiguousarray(own[:, chains])

    def _adjusting(self, chains: np.ndarray) -> Adjusting:
        return Adjusting(self._fits[0]._covariates, self._owns[chains], self._counts[chains], self._factors[chains])

    def through(self, start: int, tile: Any) -> Iterator[int]:
        """The next block, whose first column is ``start``, piece by piece: the number of each, moved or not, when it is done."""
        for number, *_same in zip(*(fit._of_block() for fit in self._fits), strict=True):
            movers = tuple(at for at, fit in enumerate(self._fits) if number in fit._moving)
            if movers:
                self._sweep_those(movers, number, *self._fits[movers[0]]._there(number, start, tile))
            yield number

    def _sweep_those(self, movers: tuple[int, ...], number: int, here: slice, genotypes: _Genotypes) -> None:
        """A piece that only the fits ``movers`` move in this read, or all: together those that take it whole, and by itself each one that takes it in parts."""
        whole = tuple(at for at in movers if self._fits[at].cuts[number] == 1)
        for those in ([whole] if whole else []) + [(at,) for at in movers if self._fits[at].cuts[number] > 1]:
            self._sweep_in_parts(those, number, here, genotypes)
            if again := tuple(at for at in those if self._fits[at]._cut_anew(number, here.stop - here.start)):
                self._sweep_those(again, number, here, genotypes)

    def _sweep_in_parts(self, movers: tuple[int, ...], number: int, here: slice, genotypes: _Genotypes) -> None:
        """The piece part by part (``YesNoChains._parts``), whose steps a trait's people take or leave one part after the other."""
        fits, chains = [self._fits[at] for at in movers], np.concatenate([self._chains[at] for at in movers])
        if movers not in self._commons:
            self._commons[movers] = _Common.each_other(fits)
        # The product, the draws and the residuals take the movers' columns beside each other.
        whole, common, members = chains.size == self._carried.shape[1], self._commons[movers], fits[0]._pieces.members[here]
        carried, weights = self._columns(self._carried, chains), self._columns(self._weights, chains)
        lies, sums = _Lies.at(common, number, here, genotypes), np.empty((chains.size, len(SUMS) + fits[0]._numbers, members.size))
        for fit in fits:
            fit._all_told(here, genotypes)
        image = self._image if whole else np.zeros(carried.shape, dtype=np.float32)
        given, people = (carried, weights, self._adjusting(chains)), self._people.of_chains(chains)
        parts = fits[0]._parts(number, members.size)
        for part, those in enumerate(parts):
            place, own = number + (part << 32), members[those]  # no other piece's
            if len(parts) == 1:
                at, linked, there = lies, [weighed.links[number] for weighed in common.weighed], genotypes
            else:
                at, there = lies.part(those), genotypes_among(genotypes.codes, genotypes.record[those])
                linked = [links(at.tables[among], load[:, : weighed.lanes], left) for weighed, among, load, left in zip(common.weighed, common.among.tolist(), at.loads, at.left)]
            beyond, signs = np.concatenate([fit._beyond(own) for fit in fits]), fits[0]._sign[own]
            slopes = slopes_there(there, signs, beyond, image, *given, people)
            effect, steps, risen = _drawn(fits, common, own, place, at, *zip(*linked), there.record, slopes, beyond)
            # What can fail comes before the fits take their effects: a read that breaks off has moved a part or it hasn't, and comes by the whole piece again.
            taken = move_if(there, signs, steps, image, *given, people, risen + np.concatenate([_bars(fit._streams, place) for fit in fits]))
            if not whole:
                self._carried[:, chains] = carried
            self._people.beside[:, chains], self._people.led[:, chains] = people.beside, people.led
            for fit, its in zip(fits, common.of):
                fit._put(number, own, effect[its], taken[its])
                for trait, beside in fit.beside.items():
                    its_own = slice(beside.shape[1]), np.arange(chains.size)[its][fit._chains_of(trait)[1]]
                    beside[:], fit.led[trait][:] = people.beside[its_own].T, people.led[its_own].T
            sums[:, :, those] = _seen(fits, common, own, there.record, slopes_there(there, signs, None, image, *given, people))
        for fit, its in zip(fits, common.of):
            fit._count(number, members, sums[its])


class YesNoChains(PieceChains):
    """Chains of yes/no traits. Their ``passes`` over a piece come in pairs, there and back, and all count (``yes_no_visits._own_passes``). They have no pairs of their own, since most effects follow from one uniform number:
    both chains would go the same way."""

    asks = True
    _HELD = (*PieceChains._HELD, "taken", "middle")
    _set_of = staticmethod(_YesNoSet)
    _bytes = staticmethod(yes_no_bytes)

    def __init__(
        self, source: Any, pieces: Pieces, group: np.ndarray, sign: np.ndarray, models: Mapping[int, Model], *, names: np.ndarray, sets: Sequence[int], passes: int, seed: int, numbers: int = 0, layouts: int = 1,
    ) -> None:
        if passes % 2:
            raise ValueError(f"a yes/no trait's passes come in pairs, there and back, not {passes}")
        super().__init__(source, pieces, group, sign, models, names=names, sets=sets, passes=passes, seed=seed, numbers=numbers, layouts=layouts)
        members, broker = pieces.members.size, current_broker()
        self._about = {trait: model.reference for trait, model in zip(self.laws, self.models)}
        self._without = {trait: reference.predictor for trait, reference in self._about.items()}  # the log odds of a chain without effects, but for the covariates' part
        self._told = {trait: np.zeros(members, dtype=bool) for trait in self._about}  # the members whose records have said what they have to about it, in the pieces' order
        self._asked = dict[int, tuple[Asked, list[int]]]()  # and who is told with it, while there are others
        if broker is not None:
            broker.reserve(HOST, len(self._about) * own_terms_bytes(members), "the likelihoods that a yes/no trait's records have by themselves").release_with(self)
        self._own = {trait: np.zeros((len(OWN_TERMS), members), dtype=np.float32) for trait in self._about}
        # How far the covariates' coefficients of a yes/no trait's chains are from the best about its reference [chains, own]; and by chain: how often its people were asked and took a piece's steps, and the same of these coefficients.
        self.beside = {trait: np.zeros((self._chains_of(trait)[1].size, self._covariates_of(trait).shape[1])) for trait in self._about}
        self.led: dict[int, np.ndarray] = {}  # within a read, how far of that the people's own slope leads (``People``)
        self.taken = np.zeros((len(("asked", "took", "coefficients drawn", "coefficients new")), self.model_count), dtype=np.int64)
        # In how many parts each piece of a layout is taken, and what its people were asked and took there last. While the chains are still on their way that changes, and a piece that hardly moved is taken again at once. Once
        # sums count (``stay``) it stays: a way to move that goes by what was taken just before wouldn't leave the posterior as it is.
        self._cuts, self._last, self.settling = [np.ones(len(own.pieces.bounds) - 1, dtype=np.int64) for own in self._layouts], np.zeros((2, len(models)), dtype=np.int64), True

    @property
    def cuts(self) -> np.ndarray:
        """In how many parts each piece of the layout is taken whose turn it is."""
        return self._cuts[self._layout]

    def _shares(self, weights: np.ndarray) -> np.ndarray | None:
        """The draws are proposals, for which everybody's tables do."""
        return super()._shares(weights) if OWN_TABLES else None

    def _covariates_of(self, trait: int) -> np.ndarray:
        """The trait's own [n, k]."""
        return self._covariates[:, self.models[self._chains_of(trait)[0]].adjusted.columns]

    def predictors(self, trait: int) -> np.ndarray:
        """The log odds of everybody in each chain of a yes/no ``trait`` as it stands [chains, n], with the covariates' best part."""
        return self._about[trait].predictors(self._residuals[self._chains_of(trait)[1]])

    def reference(self, trait: int) -> Reference:
        """What the likelihood of a yes/no ``trait`` is written about."""
        return self._about[trait]

    def write_about(self, trait: int, reference: Reference) -> None:
        """From now on the likelihood of a yes/no ``trait`` is written about ``reference``. Its chains keep their effects, and so their log odds but for the covariates' part. What its records say there
        comes with the next read that moves them. Sums from before belong to another likelihood (``restart``)."""
        (place, chains), covariates = self._chains_of(trait), self._covariates_of(trait)
        reference, odds = reference.in_steps(covariates), self.predictors(trait) + self.beside[trait] @ covariates.T
        self._residuals[chains] = reference.residuals(covariates, odds)
        self.beside[trait][:] = reference.off(covariates, odds - reference.predictors(self._residuals[chains]))
        target, = reference.residuals(covariates, self._without[trait][None])
        self.models[place] = self.models[place]._replace(root=np.sqrt(reference.weights), target=target, factor=reference.factor)
        self._about[trait], self._told[trait][:] = reference, False
        self._asked.clear()

    def stay(self) -> None:
        """From now on a yes/no trait's chains move in the same way whatever they do: each piece in as many parts as now, its likelihood written about the chains' mean effects as they are now."""
        self.settling, self.taken[:] = False, 0
        for place in range(len(self.models)):
            self.middle[place] = self.effect[self._owner == place].mean(axis=0)

    @cached_property
    def middle(self) -> np.ndarray:
        """[traits, members]: each effect's mean over a yes/no trait's chains where these began to ``stay``."""
        return np.zeros((len(self.models), self.effect.shape[1]), dtype=np.float32)

    def _beyond(self, members: np.ndarray) -> np.ndarray:
        """How far the effects of ``members`` are, in each chain of a yes/no trait, from the place that its likelihood is written about at this visit [chains, members]. That may be any place that doesn't go by the chain's own
        effects there: the mean of the trait's other chains, as long as these are on their way, and then ``middle`` (``stay``)."""
        effect = self.effect.take(members, axis=1)
        if not self.settling:
            return effect - self.middle.take(members, axis=1)[self._owner]
        for place in range(len(self.models)):
            its = np.flatnonzero(self._owner == place)
            if its.size > 1:
                own = effect[its]
                effect[its] = (its.size * own - own.sum(axis=0)) / (its.size - 1)
        return effect

    def restart(self) -> None:
        self.stay()
        super().restart()

    def grown(self) -> Iterator[Grown]:
        """Of each chain in its order, the likelihood of its people as its effects grow together. The chains are of one yes/no trait or of its starts."""
        for trait, reference in self._about.items():
            model = self.models[self._chains_of(trait)[0]]
            without, = reference.predictors(model.target[None])
            yield from as_they_grow(model.labels, self._covariates_of(trait), reference, without, self.predictors(trait))

    def _draw_beside(self) -> None:
        """The covariates' coefficients of a yes/no trait's chains are drawn anew, given the effects."""
        self.led = {}
        for trait, own in self.beside.items():
            place, chains = self._chains_of(trait)
            model, odds = self.models[place], self.predictors(trait)
            for at, k, grown in zip(range(len(own)), chains.tolist(), as_they_grow(model.labels, self._covariates_of(trait), self._about[trait], odds[0], odds)):
                own[at], new = grown.drawn(own[at], np.random.default_rng(self._streams[k]))
                self.taken[2:, k] += 1, new

    def took(self) -> np.ndarray:
        """Since the chains were made or began to ``stay``: how often the people of each yes/no trait's chain took the steps of a piece that they were asked for, and its new coefficients of the covariates, as a share [2,
        chains]."""
        return self.taken[[1, 3]] / np.maximum(self.taken[[0, 2]], 1)

    def moves_on(self, when: str) -> None:
        """An error where some chain of a yes/no trait stands still, as far as it has been asked often enough to tell."""
        asked, took = self.taken[:2]
        still = (took < _STUCK * asked) & (bdtr(took, asked, _FEW) < _BY_CHANCE)
        if still.any():
            raise FloatingPointError(f"the people of a yes/no trait took {took[still].sum()} of {asked[still].sum()} steps of {still.sum()} of its chains {when}: its likelihood is written too far from where they are")

    def held(self) -> dict[str, Any]:
        """What the records say about a trait's ``Reference`` they say again where the chains go on."""
        found = super().held() | {
            "about": {trait: tuple(reference) for trait, reference in self._about.items()}, "beside": {trait: own.copy() for trait, own in self.beside.items()}, "settling": self.settling,
            "cuts": [own.copy() for own in self._cuts],
        }
        return found if self._under_way is None else found | {"led": {trait: own.copy() for trait, own in self.led.items()}}

    def go_on(
        self, residuals: np.ndarray, reads: int, about: Mapping[int, tuple[np.ndarray, ...]] | None = None, beside: Mapping[int, np.ndarray] | None = None, led: Mapping[int, np.ndarray] | None = None,
        settling: bool = True, cuts: Sequence[np.ndarray] = (), **held: Any,
    ) -> None:
        for trait, reference in (about or {}).items():
            self.write_about(trait, Reference(*reference))
            self.beside[trait][:] = 0.0 if beside is None else beside[trait]
        super().go_on(residuals, reads, **held)
        self.led, self.settling = {trait: np.array(own) for trait, own in (led or {}).items()}, settling
        for own, others in zip(self._cuts, cuts):
            own[:] = others

    def begin(self, noise: np.ndarray, pieces: Sequence[int] | None = None, gather: Gather | None = None) -> None:
        if np.any(np.asarray(noise) != 1.0):
            raise ValueError("a yes/no trait's noise is in its weights")
        super().begin(noise, pieces, gather)
        if self._midway is None:
            self._draw_beside()

    def _all_told(self, here: slice, genotypes: _Genotypes) -> None:
        """The records of a piece have said what they have to about every trait afterwards."""
        for trait, told in self._told.items():
            if not told[here].all():
                self._tell(trait, here, genotypes)

    def _tell(self, trait: int, here: slice, genotypes: _Genotypes) -> None:
        """What the records of a piece say of a yes/no ``trait`` about its reference, and so of all that have the same one, as the starts of a law do."""
        members = self._pieces.members[here]
        if trait not in self._asked:
            columns, reference = self.models[self._chains_of(trait)[0]].adjusted.columns, self._about[trait]
            alike = [
                own for own, other in self._about.items()
                if np.array_equal(self.models[self._chains_of(own)[0]].adjusted.columns, columns) and all(map(np.array_equal, other, reference))
            ]
            self._asked[trait] = Asked.about(reference, self._covariates[:, columns]), alike
        asked, alike = self._asked[trait]
        found = terms_of(genotypes.codes, asked).of(genotypes.record, self._sign[members])
        for own in alike:
            self._squares[self._chains_of(own)[0]][members] = found.square
            for into, name in zip(self._own[own], OWN_TERMS, strict=True):
                into[members] = getattr(found, name)
            self._told[own][here] = True
        if all(self._told[own].all() for own in alike):
            del self._asked[trait]

    def _put(self, number: int, members: np.ndarray, effect: np.ndarray, taken: np.ndarray) -> None:
        """The ``effect`` [chains, members] that the draws left at ``members`` of the piece ``number``, in the chains that have ``taken`` them."""
        if not taken.all():
            effect[~taken] = self.effect[np.ix_(~taken, members)]
        self.effect[:, members] = effect
        self.taken[:2] += np.ones(taken.size, dtype=np.int64), taken
        self._last += np.bincount(self._owner, minlength=len(self.models)), np.bincount(self._owner[taken], minlength=len(self.models))

    def _parts(self, number: int, width: int) -> list[slice]:
        """The piece ``number`` of so many members in the parts that it is taken in, whose borders are elsewhere at every read."""
        size = -(-width // int(self.cuts[number]))
        # With bit 63 it is no number that a piece or a part of one has (``_YesNoSet._sweep_in_parts``).
        first = 0 if size == width else int(_keys(self._streams[:1], number + (1 << 63))[0]) % size
        ends = sorted({0, *range(first, width, size), width})
        return [slice(*own) for own in zip(ends, ends[1:])]

    def _cut_anew(self, number: int, width: int) -> bool:
        """In how many parts the piece ``number`` of so many members is taken from now on. Whether it is to be taken again now."""
        (asked, took), self._last = self._last, np.zeros_like(self._last)
        if not self.settling:
            return False
        if finer := np.any(took < _FEW * asked) and width > _SMALLEST * self.cuts[number]:
            self.cuts[number] *= 2
        elif np.all(took > _MOST * asked):
            self.cuts[number] = max(self.cuts[number] // 2, 1)
        return bool(finer)
