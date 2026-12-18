"""Samples from the posterior of the effects, by Gibbs sweeps over the pieces of ``piece_sweeps``.

A chain has its trait's ``Model`` and its own effects, noise and overall size of the effects. At a piece one product with its genotypes
gives every chain its records' x_j'r. Then each chain goes through the piece's members several times and draws each effect from its law given all others, its node summed
over; the steps come off by the piece's table of correlations, less what the covariates explain of them (``_loads``): two records that follow the same ancestry aren't linked
beside it. In a table every person counts by their weight in the trait it belongs to, as they do in the residuals: by other links a chain's steps would not come off, and it can grow without end. So where a
yes/no trait's likelihood is written anew and its people count otherwise, the next read makes its table again. Traits in which all people count alike have one together. One product moves all residuals. So the residual is that of the effects as they
are held, and what the table rounds away is gone at the piece's next product. These products are most of a read, and in single precision: what that rounds in x_j'r is far below the spread that the
people's noise gives it.

A record's effect on a yes/no trait is drawn from the likelihood that it has by itself (``yes_no_terms``), at a noise of 1. What it is written about moves with the chains (``write_about``). That is right about
those log odds alone, so what a chain draws at a piece is a proposal: its people's own likelihood takes all of it or leaves it (``move_if``), and the covariates' coefficients are drawn from that before every read. So a chain has
the posterior of the people's likelihood wherever its own is written about; if that is far from where it stands, it stays where it is more often."""
from __future__ import annotations

import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import cached_property
from itertools import zip_longest
from typing import Any, NamedTuple

import numba
import numpy as np
from scipy.special import bdtr

from sv_pgs.compiled import compiled
from sv_pgs.covariates import Adjusted
from sv_pgs.dual_solve import BlockWork, looking
from sv_pgs.lanes import LANES
from sv_pgs.fit_journal import midway
from sv_pgs.host_kernels import launch
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.piece_sweeps import _UNIT, PIECE, WHOLE, Adjusting, People, Pieces, _Genotypes, _Tables, _tables, genotypes_among, genotypes_at, led_now, move, move_if, shares_of, slopes_there
from sv_pgs.progress import timing
from sv_pgs.shared_rows import PEOPLE, column_sums
from sv_pgs.visits import KINDS, OWN_TERMS, SUMS, WORD, Law, Laws, draw, laid, lead, links, look, own_numbers, shared_by_chains
from sv_pgs.yes_no_terms import Asked, Grown, Reference, _weak_prior, as_they_grow, terms_of


OWN_TABLES = False
LAYOUTS = 2
"""The chains that sample take turns between so many ways to cut the records into pieces (``PieceChains``), as those on a card do (``card_sampler.two_layouts``)."""


@compiled(parallel=True, nogil=True)
def _add_up(found, sets, members, sums):
    """What each chain has ``found`` [chains, quantities, members of the piece] comes to that of its set, of ``sets``, in ``sums`` [sets, quantities, members]."""
    for quantity in numba.prange(found.shape[1]):
        for chain in range(found.shape[0]):
            for j in range(members.shape[0]):
                sums[sets[chain], quantity, members[j]] += found[chain, quantity, j]


def _keys(streams: np.ndarray, number: int) -> np.ndarray:
    """A seed for each chain at the piece ``number``, out of its stream for this read: what SplitMix64 gives at that place (Steele, Lea and Flood 2014), in whole numbers of 64 bits. The three odd
    numbers and the shifts by 30, 27 and 31 bits are that generator's own: 0x9e3779b97f4a7c15, 0xbf58476d1ce4e5b9 and 0x94d049bb133111eb. A seed is the upper 32 bits."""
    mixed = streams + np.uint64((number + 1) * 0x9E3779B97F4A7C15 % 2**64)
    mixed = (mixed ^ (mixed >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    mixed = (mixed ^ (mixed >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return ((mixed ^ (mixed >> np.uint64(31))) >> np.uint64(32)).astype(np.int64)


def _bars(streams: np.ndarray, number: int) -> np.ndarray:
    """The log of a uniform number for each chain at the piece ``number``, beside its ``_keys`` there."""
    return np.log((_keys(~streams, number) + 0.5) / 2.0**32)


def _loads(genotypes: _Genotypes, directions: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How much of each member's standard deviation, with the people's ``weights`` [n], goes along each of the covariates' ``directions`` [n, k] (``Adjusted.directions_among``); and the
    share of its variance that they leave. Two members' correlation beside the covariates is what the table of these weights has, less the product of their loads, over the roots of
    those shares."""
    codes, counted, count = genotypes.codes, weights[:, None], float(weights.sum())
    products = codes.back(np.hstack([counted, np.sqrt(counted) * directions]))
    spread = codes.back_squared(counted)[:, 0] - np.square(products[:, 0]) / count
    varies = spread > count * np.finfo(np.float64).eps
    loads = products[:, 1:] * np.where(varies, 1.0 / np.sqrt(np.where(varies, spread, 1.0)), 0.0)[:, None]
    # A member that the covariates explain altogether has squares of about 0, and so no pull on the others, whatever is left of it here.
    left = np.maximum(1.0 - np.square(loads).sum(axis=1), _UNIT)
    return loads[genotypes.record].astype(np.float32), left[genotypes.record]


class Model(NamedTuple):
    """A trait as its chains begin, all by record in the fit's own order: ``root`` W^1/2 and ``target`` W^1/2 (z - C g) [n], what the residuals are without any effect, F with F F' = (C'W C)^+ for its
    covariates ``adjusted``, the ``squares`` ||x_j||^2 and its ``law``, of a yes/no trait also the ``labels``. The chains have no effects at first, or begin at an ``effect`` m with the ``residual`` W^1/2 (z - X m - C g). A yes/no trait's
    likelihood is written about its ``reference``, and its squares come from the reads. Chains only read these arrays, so fits that have some of them in common share them."""

    adjusted: Adjusted
    root: np.ndarray
    target: np.ndarray
    factor: np.ndarray
    squares: np.ndarray | None
    law: Law
    effect: np.ndarray | None = None
    residual: np.ndarray | None = None
    reference: Reference | None = None
    labels: np.ndarray | None = None

    @classmethod
    def yes_no(cls, adjusted: Adjusted, reference: Reference, labels: np.ndarray, law: Law) -> Model:
        """A yes/no trait without effects."""
        reference = reference.in_steps(adjusted.own)
        target, = reference.residuals(adjusted.own, reference.predictor[None])
        return cls(adjusted, np.sqrt(reference.weights), target, reference.factor, None, law, reference=reference, labels=labels)


def chains_bytes(chains: int, members: int, samples: int, nodes: int, numbers: int = 0, asks: bool = False) -> int:
    """The host's bytes of ``chains`` of one trait, beside its ``Model``, the laws they are told of and the sums of their sets. Each holds its effects and of every person its residual, in a read also the
    weight, image and carried residual in single precision and, as it begins or ends, the residual once more (``_OneSet``); and what it finds at a piece, moving or not, also for ``numbers`` of the law. The people of a yes/no trait are asked by three more numbers each, which counts as one a chain. The piece's
    terms under each node, and what was seen of the nodes, are there once for each processor."""
    single, double, piece = np.dtype(np.float32).itemsize, np.dtype(np.float64).itemsize, min(PIECE, members)
    of_people = single * (len(("weight", "image", "carried")) + asks * len(("slope of its people",))) + double * len(("residual", "weighted by person"))
    at_piece = double * (len(SUMS) + numbers + len(("square", "step", "effect")))
    on_processor = single * max((KINDS + 2) * (nodes + LANES), own_numbers(nodes, numbers))
    return (chains + asks) * single * members + chains * (of_people * samples + at_piece * piece) + min(chains, numba.get_num_threads()) * on_processor * piece


def averaging_bytes(sets: int, members: int) -> int:
    """The host's bytes of the sums of ``sets`` of chains, in whose place their averages come at the end (``last_averages``), and of the visits that one set's are divided by."""
    return np.dtype(np.float64).itemsize * (sets * len(SUMS) + 1) * members


def own_terms_bytes(members: int) -> int:
    """The host's bytes of the likelihoods that a yes/no trait's records have by themselves, their squares among them, and of who has said its own."""
    return members * (np.dtype(np.float32).itemsize * len(OWN_TERMS) + np.dtype(np.float64).itemsize + np.dtype(bool).itemsize)


def explained_bytes(members: int, covariates: int) -> int:
    """The host's bytes of what one set of ``covariates`` explains of each member (``_loads``), the loads filled up to whole lanes, and of who may trade places beside it (``links``)."""
    row = np.dtype(np.int64).itemsize + np.dtype(np.uint64).itemsize * -(-min(PIECE, members) // WORD)
    return members * (np.dtype(np.float32).itemsize * -(-covariates // LANES) * LANES + np.dtype(np.float64).itemsize + row)


_FEW, _MOST = 0.25, 0.75
"""A piece is taken in twice as many parts where a yes/no trait's people take fewer of its steps than the first, and in half as many where more than the second: chosen by hand, half of them about being what moves a chain the
farthest for its time."""

_STUCK = 0.05
"""A yes/no trait's people take a smaller share of a chain's steps only where its likelihood is written about something else than the chain is at. Then it stands still, and what it says isn't the posterior."""

_BY_CHANCE = 1e-4
"""How seldom a chain that takes ``_FEW`` of its steps may have taken as few of those it was asked for as one that is said to stand still."""

_SMALLEST = 8
"""The members of a part, at least. With so few of them a likelihood written about other log odds is off by what these few do to each other alone."""

_HELD = ("effect", "sums", "sizes", "visits", "taken", "middle")


Gather = Callable[[int, np.ndarray, np.ndarray], None]


def one_read(_source: Any, wanted: list[tuple[PieceChains, np.ndarray, Sequence[int] | None, Gather | None]]) -> BlockWork:
    """A read for each of ``wanted``, with what its ``PieceChains.begin`` takes, all in one read of the genotypes."""
    for chains, noise, pieces, gather in wanted:
        chains.begin(noise, pieces, gather)
    sets = [_OneSet(own) for own in _alike([chains for chains, *_rest in wanted])]

    def block(start: int, _stop: int, tile: Any, _shared: dict, _rows: dict) -> None:
        # All sets are at a piece before the next one comes, so what is kept of a piece is needed in one go.
        for _numbers in zip_longest(*(own.through(start, tile) for own in sets)):
            pass
        for chains, *_rest in wanted:
            chains.passed()

    return BlockWork(block=block, answers=lambda: [chains.end() for chains, *_rest in wanted], in_order=True, looks_at=looking([chains.looks_at for chains, *_rest in wanted]))


# Measured at 100,000 people and records on 16 processors: a trait took 36 s with 256 chains in a set, 40 s with 1,024 and 53 to 56 s with its own 32. A chain
# has the same bits in each, so it changes the time alone.
_TOGETHER = 256
"""The most chains in a set of several fits. A processor draws whole chains, so the more there are, the less of the time some wait for the last ones; but the residuals of very many side by side take longer."""


def _alike(wanted: Sequence[PieceChains]) -> list[list[PieceChains]]:
    """The fits whose chains can go through a piece as one set, in sets of at most ``_TOGETHER`` chains or of one fit."""
    sets: list[list[PieceChains]] = []
    for chains in wanted:
        room = _TOGETHER - chains.model_count
        found = next((own for own in sets if sum(other.model_count for other in own) <= room and own[0].goes_with(chains)), None)
        if found is None:
            sets.append([chains])
        else:
            found.append(chains)
    return sets


def widest_set(chains: int, fits: int) -> int:
    """The most chains that a set of so many ``fits`` has, none of them with more than ``chains`` (``_alike``)."""
    return min(fits * chains, max(chains, _TOGETHER))


class _Weighed:
    """What the members have by people's ``weights`` [n] in a trait and by its covariates, made piece by piece as reads come by: how much of each member the covariates explain (``_loads``), and who may
    trade places beside them (``links``). The correlations come from ``tables``."""

    def __init__(self, tables: _Tables, weights: np.ndarray, adjusted: Adjusted, members: int) -> None:
        self.tables, self.weights, self.everybody, self._directions = tables, weights, adjusted.everybody, adjusted.directions_among(weights)
        self.lanes, broker = -(-self._directions.shape[1] // LANES) * LANES, current_broker()
        if broker is not None:
            broker.reserve(HOST, explained_bytes(members, self.lanes), "what covariates explain of each record, and its partners beside them").release_with(self)
        self.load, self.left = np.zeros((members, self.lanes), dtype=np.float32), np.empty(members)
        self.links: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def at(self, number: int, here: slice, genotypes: _Genotypes, table: np.ndarray) -> None:
        """The loads and partners of the members of the piece ``number``, whose correlations are the ``table``, are there afterwards."""
        if number not in self.links:
            load, self.left[here] = _loads(genotypes, self._directions, self.weights)
            self.load[here, : load.shape[1]], self.links[number] = load, links(table, load, self.left[here])


class _Layout(NamedTuple):
    """One way to cut the members into ``pieces``, and what each trait goes by there, None before a read."""

    pieces: Pieces
    by_trait: list[_Weighed | None]


class _Common(NamedTuple):
    """What the chains of one or several fits have together for a read, as the loop takes it (``draw``)."""

    weighed: list[_Weighed]
    tables: list[_Tables]
    covered: np.ndarray
    """[traits]: which of ``weighed`` is a trait's."""
    among: np.ndarray
    """[weighed]: which of ``tables`` it goes by."""
    lanes: np.ndarray
    owner: np.ndarray
    """[chains]: each one's trait."""
    laid: tuple[np.ndarray, ...]
    sizes: np.ndarray
    noise: np.ndarray
    of: list[slice]
    """Each fit's chains among all."""

    @classmethod
    def each_other(cls, fits: Sequence[PieceChains]) -> _Common:
        by_trait = [own for fit in fits for own in fit._by_trait]
        weighed = list(dict.fromkeys(by_trait))
        tables = list(dict.fromkeys(own.tables for own in weighed))
        traits, ends = np.cumsum([0, *(len(fit.laws) for fit in fits)]), np.cumsum([0, *(fit.model_count for fit in fits)]).tolist()
        return cls(
            weighed, tables, np.array([weighed.index(own) for own in by_trait], dtype=np.int64), np.array([tables.index(own.tables) for own in weighed], dtype=np.int64),
            np.array([own.lanes for own in weighed], dtype=np.int64), np.concatenate([fit._owner + before for fit, before in zip(fits, traits)]),
            laid([law for fit in fits for law in fit.laws.values()], fits[0]._numbers), np.concatenate([fit.sizes for fit in fits]), np.concatenate([fit._noise for fit in fits]),
            [slice(first, last) for first, last in zip(ends, ends[1:])],
        )


class _Lies(NamedTuple):
    """What a piece's members have for the chains of a set, or some of its members: the ``tables`` of ``_Common`` [tables, members, members], and by set of people the covariates' ``loads`` and what these have ``left`` of each."""

    tables: np.ndarray
    loads: np.ndarray
    left: np.ndarray

    @classmethod
    def at(cls, fits: Sequence[PieceChains], common: _Common, number: int, here: slice, genotypes: _Genotypes) -> _Lies:
        """The piece ``number``, whose records have said what they have to about every yes/no trait afterwards."""
        width = here.stop - here.start
        tables, loads = np.empty((len(common.tables), width, width), dtype=np.int16), np.zeros((len(common.weighed), width, int(common.lanes.max())), dtype=np.float32)
        for source, into in zip(common.tables, tables):
            source.lay(number, into)
        for own, among, load in zip(common.weighed, common.among.tolist(), loads):
            own.at(number, here, genotypes, tables[among])
            load[:, : own.lanes] = own.load[here]
        for fit in fits:
            for trait, told in fit._told.items():
                if not told[here].all():
                    fit._tell(trait, here, genotypes)
        return cls(tables, loads, np.stack([own.left[here] for own in common.weighed]))

    def part(self, those: slice) -> _Lies:
        return _Lies(np.ascontiguousarray(self.tables[:, those, those]), self.loads[:, those].copy(), self.left[:, those].copy())


class _Told(NamedTuple):
    """What the draws of the chains of ``fits`` go by at some ``members``: the yes/no traits' ``terms`` by the place of the trait, the ``laws`` there, and by chain the ``effect`` and the ``squares`` [chains, members]."""

    terms: dict[int, np.ndarray]
    laws: Laws
    effect: np.ndarray
    squares: np.ndarray

    @classmethod
    def at(cls, fits: Sequence[PieceChains], common: _Common, members: np.ndarray) -> _Told:
        terms = {at: fit._own[trait][:, members] for at, (fit, trait) in enumerate((fit, trait) for fit in fits for trait in fit.laws) if trait in fit._own}
        laws = Laws(*common.laid, *map(np.stack, zip(*(law.at(members) for fit in fits for law in fit.laws.values()))))
        return cls(terms, laws, np.concatenate([fit.effect.take(members, axis=1) for fit in fits]), np.stack([values[members] for fit in fits for values in fit._squares])[common.owner])


def _drawn(
    fits: Sequence[PieceChains], common: _Common, members: np.ndarray, place: int, lies: _Lies, linked: Sequence[np.ndarray], partners: Sequence[np.ndarray], record: np.ndarray, products: np.ndarray,
    beyond: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The passes of every chain of the ``fits`` over the ``members`` of a piece or a part of it, with the ``products`` [records, chains] of their ``record`` s: the members' effects and how far each went [chains, members], of
    measured traits the sums over the passes that count, and of yes/no traits what their likelihood gained (``draw``). ``place``: what their random numbers there go by. ``linked`` and ``partners`` are those of ``links``, by
    set of people. A yes/no trait's products are those at the place that its chains are ``beyond`` [chains, members] (``slopes_there``)."""
    first, told, slopes = fits[0], _Told.at(fits, common, members), products
    effect, steps, signs = told.effect, told.effect.astype(np.float64), first._sign[members]
    found, risen = np.empty((len(effect) if beyond is None else 0, len(SUMS) + first._numbers, members.size)), np.empty(len(effect))
    keys, ends = np.concatenate([_keys(fit._streams, place) for fit in fits]), np.cumsum([0, *map(len, linked)])
    if beyond is not None:
        products = np.empty_like(slopes)
        launch(lead, slopes, products, record, signs, lies.tables, common.among, lies.loads, common.lanes, lies.left, common.owner, common.covered, told.squares, beyond)
    for tasks, likelihoods in shared_by_chains(told.terms, told.squares, told.laws, common.owner, common.sizes, products, slopes, record, signs, effect):
        launch(
            draw, tasks, products, slopes, record, signs, lies.tables, common.among, lies.loads, common.lanes, lies.left, np.concatenate(linked), ends, np.stack(partners), told.laws, likelihoods, common.owner,
            common.covered, common.sizes, told.squares, common.noise, first._before, first._passes, keys, effect, steps, found, risen,
        )
        del likelihoods
    return effect, steps, found, risen


def _seen(fits: Sequence[PieceChains], common: _Common, members: np.ndarray, record: np.ndarray, slopes: np.ndarray) -> np.ndarray:
    """What ``_drawn`` has as sums, of yes/no traits: from where the people have let each chain go, with the ``slopes`` [records, chains] of their log likelihood there (``look``). It counts for as many visits as it has
    passes."""
    first, told, signs = fits[0], _Told.at(fits, common, members), fits[0]._sign[members]
    found = np.empty((len(told.effect), len(SUMS) + first._numbers, members.size))
    for tasks, likelihoods in shared_by_chains(told.terms, told.squares, told.laws, common.owner, common.sizes, slopes, slopes, record, signs, told.effect):
        launch(look, tasks, slopes, record, signs, told.laws, likelihoods, common.owner, common.sizes, told.squares, told.effect, found)
        del likelihoods
    found *= first._passes
    return found


class _OneSet:
    """The chains of ``fits``, one or several, as one set for a read that all of them have begun. What a step changes for all people is in one array, of which each fit has its columns: so one
    product serves a piece for all of them, and no processor waits while another fit's few chains are drawn. Each chain has the same bits whatever stands beside it."""

    def __init__(self, fits: Sequence[PieceChains]) -> None:
        self._fits, self._commons = list(fits), dict[tuple[int, ...], _Common]()
        models, ends = [model for fit in fits for model in fit.models], np.cumsum([0, *(fit.model_count for fit in fits)]).tolist()
        owner = np.concatenate([fit._owner + before for fit, before in zip(fits, np.cumsum([0, *(len(fit.models) for fit in fits)]))])
        counts = np.array([model.adjusted.columns.size for model in models], dtype=np.int64)
        owns, factors = np.full((len(models), int(counts.max())), -1, dtype=np.int64), np.zeros((len(models), int(counts.max()), int(counts.max())))
        for model, count, own, factor in zip(models, counts, owns, factors):
            own[:count], factor[:count, :count] = model.adjusted.columns, model.factor
        self._chains, self._owns, self._counts, self._factors = [np.arange(*own) for own in zip(ends, ends[1:])], owns[owner], counts[owner], factors[owner]
        self._weights = np.square(np.column_stack([model.root for model in models])).astype(np.float32).take(owner, axis=1)
        self._carried, self._sums = np.empty_like(self._weights), np.empty(owner.size)
        for fit, own in zip(fits, zip(ends, ends[1:])):
            fit._laid_into(self._carried[:, slice(*own)], self._sums[slice(*own)])
        self._image = np.zeros(self._carried.shape, dtype=np.float32)  # after what laying out takes, which is gone
        self._people = self._people_of(fits, owns.shape[1])

    def _people_of(self, fits: Sequence[PieceChains], places: int) -> People | None:
        """The people of the yes/no traits, None where there is none."""
        of, said, weak, beside = np.full(self._sums.size, -1, dtype=np.int64), [], [], np.zeros((places, self._sums.size))
        for fit, chains in zip(fits, self._chains):
            for trait, reference in fit._about.items():
                (place, its), counted = fit._chains_of(trait), reference.weights > 0.0
                of[chains[its]], labels = len(said), fit.models[place].labels
                own = np.stack([np.where(counted, 2.0 * labels - 1.0, 0.0), reference.weights * reference.predictor + reference.pull, np.divide(1.0, reference.weights, out=np.zeros(labels.size), where=counted)])
                said.append(own.astype(np.float32))
                weak.append(_weak_prior(labels[counted]))
                beside[: fit.beside[trait].shape[1], chains[its]] = fit.beside[trait].T
        if not said:
            return None
        people = People(np.stack(said, axis=2).transpose(1, 2, 0).copy(), np.array(weak, dtype=np.float32), of, beside, np.zeros_like(beside), np.empty((len(self._image), 0), dtype=np.float32))
        asked = np.flatnonzero(of >= 0)
        people.led[:, asked] = led_now(*(self._columns(own, asked) for own in (self._image, self._carried, self._weights)), self._adjusting(asked), people.of_chains(asked))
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
        """A piece that only the fits ``movers`` move in this read, or all: together the measured traits', and the yes/no traits' that take it whole, and by itself each one that takes it in parts."""
        kinds = [tuple(at for at in movers if self._fits[at].cuts[number] == 1 and self._fits[at].asks is asks) for asks in (False, True)]
        for those in [kind for kind in kinds if kind] + [(at,) for at in movers if self._fits[at].cuts[number] > 1]:
            self._sweep_in_parts(those, number, here, genotypes)
            if again := tuple(at for at in those if self._fits[at]._cut_anew(number, here.stop - here.start)):
                self._sweep_those(again, number, here, genotypes)

    def _sweep_in_parts(self, movers: tuple[int, ...], number: int, here: slice, genotypes: _Genotypes) -> None:
        """The piece part by part (``PieceChains._parts``), whose steps a yes/no trait's people take or leave one part after the other."""
        fits, chains = [self._fits[at] for at in movers], np.concatenate([self._chains[at] for at in movers])
        if movers not in self._commons:
            self._commons[movers] = _Common.each_other(fits)
        # The product, the draws and the residuals take the movers' columns beside each other.
        whole, common, members = chains.size == self._sums.size, self._commons[movers], fits[0]._pieces.members[here]
        carried, weights = self._columns(self._carried, chains), self._columns(self._weights, chains)
        lies, sums = _Lies.at(fits, common, number, here, genotypes), np.empty((chains.size, len(SUMS) + fits[0]._numbers, members.size))
        image = self._image if whole else np.zeros(carried.shape, dtype=np.float32)
        given, people = (carried, weights, self._adjusting(chains)), self._people.of_chains(chains) if fits[0].asks else None
        parts = fits[0]._parts(number, members.size)
        for part, those in enumerate(parts):
            place, own = number + (part << 32), members[those]  # no other piece's
            if len(parts) == 1:
                at, linked, there = lies, [weighed.links[number] for weighed in common.weighed], genotypes
            else:
                at, there = lies.part(those), genotypes_among(genotypes.codes, genotypes.record[those])
                linked = [links(at.tables[among], load[:, : weighed.lanes], left) for weighed, among, load, left in zip(common.weighed, common.among.tolist(), at.loads, at.left)]
            beyond, signs = None if people is None else np.concatenate([fit._beyond(own) for fit in fits]), fits[0]._sign[own]
            products = there.codes.back(carried, self._sums[chains], np.float32) if people is None else slopes_there(there, signs, beyond, image, *given, people)
            effect, steps, found, risen = _drawn(fits, common, own, place, at, *zip(*linked), there.record, products, beyond)
            # What can fail comes before the fits take their effects: a read that breaks off has moved a part or it hasn't, and comes by the whole piece again.
            if people is None:
                taken = np.ones(chains.size, dtype=bool)
                _curvature, self._sums[chains] = move(there, signs, steps, image, carried, weights, *given[2])
            else:
                taken, self._sums[chains] = move_if(there, signs, steps, image, *given, people, risen + np.concatenate([_bars(fit._streams, place) for fit in fits]))
            if not whole:
                self._carried[:, chains] = carried
            if people is not None:
                self._people.beside[:, chains], self._people.led[:, chains] = people.beside, people.led
            for fit, its in zip(fits, common.of):
                fit._put(number, own, effect[its], taken[its])
                for trait, beside in fit.beside.items():
                    its_own = slice(beside.shape[1]), np.arange(chains.size)[its][fit._chains_of(trait)[1]]
                    beside[:], fit.led[trait][:] = people.beside[its_own].T, people.led[its_own].T
            sums[:, :, those] = found if people is None else _seen(fits, common, own, there.record, slopes_there(there, signs, None, image, *given, people))
        for fit, its in zip(fits, common.of):
            fit._take(number, members, sums[its])


class PieceChains:
    """Chains of the traits' ``models`` over ``source``'s genotypes in ``pieces``. ``group``, ``sign``: each member's column and its sign there. A read of them is ``one_read``: ``begin``, the pieces of
    each block (``_OneSet``), and ``end``, the residuals.

    ``names`` [chains, 2]: each one's trait and its number among the trait's chains. With the ``seed`` they alone decide its random numbers, so a trait's chains are the same to
    the bit whatever stands beside them. ``sets``: the set of sums that each adds to. At a visit a chain goes ``before`` times through a piece's members and then ``passes`` times
    more, which count. A yes/no trait's passes come in pairs, there and back, and all count (``visits._own_passes``). ``laws`` [trait]: at first the ``Model``'s, with an entry for the slope in each of ``numbers`` once a law has rates; they may be others at every read.

    All chains that read from one ``source`` have the tables together where their people have the same weights, whichever fit they belong to; with the same covariates also what these explain of each
    record and the partners beside them (``_Weighed``). Those that ask for the same read also go through its pieces as one set where they can.

    ``layouts``: in how many ways the members are cut into pieces. Reads of everything take turns between them. Linked records mix well only inside one piece, so where they lie on two sides of a border
    it takes a read whose borders are elsewhere. Each further way takes half as much again for the tables."""

    def __init__(
        self, source: Any, pieces: Pieces, group: np.ndarray, sign: np.ndarray, models: Mapping[int, Model], *, names: np.ndarray, sets: Sequence[int], passes: int, seed: int, before: int = 0,
        numbers: int = 0, layouts: int = 1,
    ) -> None:
        self._names, self._sets, self.model_count = np.asarray(names, dtype=np.int64), np.asarray(sets, dtype=np.int64), len(names)
        if self._names.shape != (self.model_count, 2) or self._sets.shape != (self.model_count,) or np.unique(self._names, axis=0).shape[0] != self.model_count:
            raise ValueError(f"{self.model_count} chains need a name of their own and a set of sums each")
        traits, self._owner = np.unique(self._names[:, 0], return_inverse=True)
        if traits.tolist() != sorted(models):
            raise ValueError(f"the chains are of the traits {traits.tolist()}, and there are models of {sorted(models)}")
        self.models = [models[trait] for trait in traits.tolist()]
        """Each trait's, the traits in rising order."""
        self.laws = {trait: models[trait].law for trait in traits.tolist()}
        members, people, broker = pieces.members.size, self.models[0].root.size, current_broker()
        if broker is not None:
            nodes = max(law.grid.shape[1] for law in self.laws.values())
            broker.reserve(HOST, chains_bytes(self.model_count, members, people, nodes, numbers, self.models[0].reference is not None), "the chains of effects").release_with(self)
        self._source, self._pieces, self._group, self._sign = source, pieces, np.asarray(group, dtype=np.int64), np.asarray(sign, dtype=np.float64)
        self._covariates = np.ascontiguousarray(self.models[0].adjusted.values, dtype=np.float64)
        self._residuals, self.effect = np.empty((self.model_count, people)), np.zeros((self.model_count, members), dtype=np.float32)
        for residual, effect, model in zip(self._residuals, self.effect, (self.models[own] for own in self._owner)):
            residual[:] = model.target if model.residual is None else model.residual
            if model.effect is not None:
                effect[:] = model.effect
        self.sizes = np.zeros(self.model_count)
        self._each = np.bincount(self._sets)  # how many chains a set has
        self._gather: Gather | None = None
        self._before, self._passes, self._numbers, self._seed, self.reads = before, passes, numbers, seed, 0
        # Within a read: the residuals as its pieces leave them and their sums, the pieces that had moved where it began in the middle, those that have by now, and what may save the fit after a block.
        self._under_way: tuple[np.ndarray, np.ndarray] | None = None
        self._before_it, self._moved = 0, 0
        self._midway: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.saves: Callable[[], None] | None = None
        moved = [pieces.moved(PIECE * turn // layouts) for turn in range(1, layouts)]
        # Where no block is longer than a piece they are all the same, and the pieces stay as they are.
        self._layouts = [_Layout(own, [None] * len(models)) for own in (pieces, *(own for own in moved if own.key != pieces.key))]
        self._by_trait = self._layouts[0].by_trait
        self._about = {trait: model.reference for trait, model in zip(self.laws, self.models) if model.reference is not None}
        self.asks = bool(self._about)
        if len(self._about) not in (0, len(self.models)):
            raise ValueError("measured and yes/no traits need chains of their own")
        self._without = {trait: reference.predictor for trait, reference in self._about.items()}  # the log odds of a chain without effects, but for the covariates' part
        self._told = {trait: np.zeros(members, dtype=bool) for trait in self._about}  # the members whose records have said what they have to about it, in the pieces' order
        self._asked = dict[int, Asked]()  # while there are others
        if broker is not None and self._about:
            broker.reserve(HOST, len(self._about) * own_terms_bytes(members), "the likelihoods that a yes/no trait's records have by themselves").release_with(self)
        self._own = {trait: np.zeros((len(OWN_TERMS), members), dtype=np.float32) for trait in self._about}
        if self._about and passes % 2:
            raise ValueError(f"a yes/no trait's passes come in pairs, there and back, not {passes}")
        # How far the covariates' coefficients of a yes/no trait's chains are from the best about its reference [chains, own]; and by chain: how often its people were asked and took a piece's steps, and the same of these coefficients.
        self.beside = {trait: np.zeros((self._chains_of(trait)[1].size, self._covariates_of(trait).shape[1])) for trait in self._about}
        self.led: dict[int, np.ndarray] = {}  # within a read, how far of that the people's own slope leads (``People``)
        self.taken = np.zeros((4, self.model_count), dtype=np.int64)
        # In how many parts each piece of a layout is taken, and what its people were asked and took there last. While the chains are still on their way that changes, and a piece that hardly moved is taken again at once. Once
        # sums count (``stay``) it stays: a way to move that goes by what was taken just before wouldn't leave the posterior as it is.
        self._cuts, self._last, self.settling = [np.ones(len(own.pieces.bounds) - 1, dtype=np.int64) for own in self._layouts], np.zeros((2, len(models)), dtype=np.int64), True
        self.cuts = self._cuts[0]
        self._squares = [np.zeros(members) if model.squares is None else model.squares for model in self.models]

    def _chains_of(self, trait: int) -> tuple[int, np.ndarray]:
        """The place of a ``trait``, and which chains are its."""
        place = list(self.laws).index(trait)
        return place, np.flatnonzero(self._owner == place)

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
        self._asked.pop(trait, None)

    @cached_property
    def sums(self) -> np.ndarray:
        """[sets, ``SUMS`` and then the law's numbers, members]. Made when a read first adds to them: beside few chains they are most of what a trait holds."""
        return np.zeros((self._each.size, len(SUMS) + self._numbers, self.effect.shape[1]))

    def stay(self) -> None:
        """From now on a yes/no trait's chains move in the same way whatever they do: each piece in as many parts as now, its likelihood written about the chains' mean effects as they are now."""
        self.settling, self.taken[:] = False, 0
        for place in range(len(self.models) if self.asks else 0):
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

    @cached_property
    def visits(self) -> np.ndarray:
        """[members]: how often each chain has added a member's laws to the sums of its set."""
        return np.zeros(self.effect.shape[1], dtype=np.int64)

    def restart(self) -> None:
        """The sums begin again: what came before was the way there."""
        self.stay()
        for name in ("sums", "visits"):
            vars(self).pop(name, None)

    def averages(self) -> np.ndarray:
        """[sets, ``SUMS`` and then the law's numbers, members]: the sums over the passes since ``restart``. A member that no read has moved has none."""
        return self._over_visits(self.sums.copy())

    def last_averages(self) -> np.ndarray:
        """``averages`` in the place of the sums, which end with them."""
        sums = self.sums
        del self.sums
        return self._over_visits(sums)

    def _over_visits(self, sums: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            for own, each in zip(sums, self._each.tolist(), strict=True):
                own /= each * self.visits
        return sums

    def resize(self, factors: np.ndarray) -> None:
        """Every chain's effects times its factor c, and the variances they are drawn from times c^2. The residuals follow without a read, for their distance from what they are without any effect (the
        ``Model``'s target) goes as the effects do."""
        factors = np.asarray(factors, dtype=np.float64)
        self.sizes += 2.0 * np.log(factors)
        for effect, residual, factor, trait in zip(self.effect, self._residuals, factors, self._owner, strict=True):
            effect[:] = effect * factor
            residual *= factor
            residual += (1.0 - factor) * self.models[trait].target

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
        if self.asks and still.any():
            raise FloatingPointError(f"the people of a yes/no trait took {took[still].sum()} of {asked[still].sum()} steps of {still.sum()} of its chains {when}: its likelihood is written too far from where they are")

    def measured(self) -> np.ndarray:
        """r'r and r'target of each chain [2, chains]: with the target's own square they give a measured trait's noise, and what a factor of the effects changes."""
        chains = [(residual, self.models[trait].target) for residual, trait in zip(self._residuals, self._owner)]
        return np.array([[np.einsum("i,i", residual, residual) for residual, _target in chains], [np.einsum("i,i", residual, target) for residual, target in chains]])

    def rounds(self, share: int) -> list[range]:
        """The first layout's pieces in ``share`` sets, or as many as there are pieces, each spread over the whole genome: a learner that moves one of them a read (``begin``) has moved all
        after as many reads as there are sets."""
        pieces = len(self._layouts[0].pieces.bounds) - 1
        return [range(first, pieces, share) for first in range(min(share, max(pieces, 1)))]

    def states(self) -> np.ndarray:
        """Every chain's effects as they stand until the next read [chains, members]."""
        states = self.effect.view()
        states.flags.writeable = False
        return states

    def above(self) -> np.ndarray:
        """How many chains have each effect above 0 [members]."""
        return np.count_nonzero(self.effect > 0.0, axis=0)

    def read(self, noise: np.ndarray) -> np.ndarray:
        """One read of all genotypes, each chain at its ``noise``: the residuals [chains, n]."""
        self.saves = midway()
        return self._source.together(one_read, (self, noise, None, None))

    def residuals(self) -> np.ndarray:
        """Each chain's residual W^1/2 (z - X m - C g) after the last read [chains, n]."""
        return self._residuals.copy()  # the next read's end writes to its own

    def held(self) -> dict[str, Any]:
        """All that chains of the same names, seed and laws need to ``go_on`` elsewhere to the bit, as it stands until the next read or, within one, until its next block. What the records say about a
        yes/no trait's ``Reference`` they say there again."""
        found = {name: getattr(self, name) for name in _HELD if name in vars(self)}
        if self._under_way is not None:
            found["midway"], found["led"] = (np.array(self._next), *self._under_way), {trait: own.copy() for trait, own in self.led.items()}
        if self._about:
            found["about"], found["beside"] = {trait: tuple(reference) for trait, reference in self._about.items()}, {trait: own.copy() for trait, own in self.beside.items()}
        return {"residuals": self.residuals(), "reads": np.array(self.reads), "settling": self.settling, "cuts": [own.copy() for own in self._cuts], **found}

    def go_on(
        self, residuals: np.ndarray, reads: int, about: Mapping[int, tuple[np.ndarray, ...]] | None = None, beside: Mapping[int, np.ndarray] | None = None,
        midway: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None, led: Mapping[int, np.ndarray] | None = None, settling: bool = True, cuts: Sequence[np.ndarray] = (), **held: np.ndarray,
    ) -> None:
        """From what others ``held``. ``midway``: they were within a read. The next one, asked for as that one was, begins after the pieces that it had moved."""
        self._midway, self.led = midway, {trait: np.array(own) for trait, own in (led or {}).items()}
        for trait, reference in (about or {}).items():
            self.write_about(trait, Reference(*reference))
            self.beside[trait][:] = 0.0 if beside is None else beside[trait]
        self._residuals[:], self.reads = residuals, int(reads)
        self.restart()
        self.settling = settling
        for own, others in zip(self._cuts, cuts):
            own[:] = others
        for name, values in held.items():
            getattr(self, name)[:] = values

    @property
    def weighed(self) -> list[_Weighed | None]:
        """What each trait's people say of the members by the weights that they have (``_Weighed``) in the first layout, None before a read. Chains of the same traits can take it over: it is made again only where the weights
        are others by the next read."""
        return self._layouts[0].by_trait

    @weighed.setter
    def weighed(self, by_trait: list[_Weighed | None]) -> None:
        self._layouts[0].by_trait[:] = by_trait

    def _weigh_anew(self) -> None:
        """Every trait goes by the weights that its people have now. What it went by before is given back first, in every layout, unless another still does, here or in other chains on the source."""
        in_use = self._source.kept().setdefault((_Weighed, self._pieces.key), weakref.WeakSet())
        weights = [np.square(model.root) for model in self.models]
        for _pieces, by_trait in self._layouts:
            by_trait[:] = [None if own is None or not np.array_equal(own.weights, now) else own for own, now in zip(by_trait, weights, strict=True)]
        for trait in [trait for trait, own in enumerate(self._by_trait) if own is None]:
            adjusted, now = self.models[trait].adjusted, weights[trait]
            # The same covariates are one array for everybody (``shared_covariates``), whoever has the trait.
            found = next((own for own in in_use if own.everybody is adjusted.everybody and np.array_equal(own.weights, now)), None)
            if found is None:
                # A yes/no trait's draws are proposals, for which everybody's tables do.
                shares = shares_of(now) if trait not in self._about or OWN_TABLES else None
                found = _Weighed(_tables(self._source, self._pieces, shares), now, adjusted, self.effect.shape[1])
                in_use.add(found)
            self._by_trait[trait] = found

    def goes_with(self, other: PieceChains) -> bool:
        """Whether both can go through a piece as one set: the same members, passes and numbers of the law, and covariates from one array."""
        own, its = ((chains._pieces.key, chains._before, chains._passes, chains._numbers) for chains in (self, other))
        return own == its and all(
            getattr(self, name) is getattr(other, name) or np.array_equal(getattr(self, name), getattr(other, name)) for name in ("_group", "_sign", "_covariates")
        )

    def begin(self, noise: np.ndarray, pieces: Sequence[int] | None = None, gather: Gather | None = None) -> None:
        """A read begins, each chain at its ``noise``, 1 for a yes/no trait. Only ``pieces`` of the first layout move, or all of the one whose turn it is; the effects of the others stay in the residuals.

        ``gather`` takes what the sums and the visits else would count, after each piece: its number, its members and their part of the sums, over this read alone.

        Where the read before broke off, for want of memory say, this is the same one, asked for again (``side_by_side``): it goes on after the last piece that moved."""
        self._gather = gather
        if self._under_way is not None:
            self._midway, self._under_way = (np.array(self._moved), *self._under_way), None
        if np.any(np.asarray(noise)[np.isin(self._names[:, 0], list(self._about))] != 1.0):
            raise ValueError("a yes/no trait's noise is in its weights")
        self._streams = np.array([np.random.SeedSequence([self._seed, trait, chain, self.reads]).generate_state(1, np.uint64)[0] for trait, chain in self._names.tolist()], dtype=np.uint64)
        layout = self.reads % len(self._layouts) if pieces is None else 0
        (self._pieces, self._by_trait), self.cuts = self._layouts[layout], self._cuts[layout]
        self._weigh_anew()
        self._noise, self._ahead, self._next = np.array(noise, dtype=np.float64), iter(self._pieces.of_block), 0
        self._moving = frozenset(range(len(self._pieces.bounds) - 1) if pieces is None else pieces)
        self._before_it = 0 if self._midway is None else int(self._midway[0])
        if self._before_it:
            self._moving = frozenset(piece for piece in self._moving if piece >= self._before_it)
        self._moved = self._before_it
        if self._midway is None:
            self._draw_beside()

    def _laid_into(self, carried: np.ndarray, sums: np.ndarray) -> None:
        """The weighted residuals with which the read goes on, by person, and their sums: ``carried`` [n, chains] and ``sums`` have them now, and get what its pieces make of them."""
        if self._midway is None:
            roots, weighted = np.stack([model.root for model in self.models]), np.empty(carried.shape)
            # A block of people at a time: so what is read by chain and written by person stays in the caches.
            for first in range(0, len(weighted), PEOPLE):
                here = slice(first, first + PEOPLE)
                weighted[here] = (roots[:, here][self._owner] * self._residuals[:, here]).T
            carried[:], sums[:] = weighted, column_sums(weighted)
        else:
            _moved, carried[:], sums[:] = self._midway
        self._under_way, self._midway = (carried, sums), None

    def looks_at(self, number: int) -> np.ndarray | None:
        """The columns of block ``number`` that this read's pieces have, None where all of them move (``BlockWork``)."""
        if len(self._moving) == len(self._pieces.bounds) - 1:
            return None
        first = sum(self._pieces.of_block[:number])
        here = [piece for piece in range(first, first + self._pieces.of_block[number]) if piece in self._moving]
        rows = [self._group[self._pieces.members[slice(*self._pieces.bounds[piece : piece + 2])]] for piece in here]
        return np.concatenate([np.zeros(0, dtype=np.int64), *rows]) - self._source.block_bounds[number][0]

    def _of_block(self) -> range:
        """The numbers of the next block's pieces."""
        count = next(self._ahead, None)
        if count is None:
            raise ValueError("a read has no block left")
        self._next += count
        return range(self._next - count, self._next)

    def _there(self, number: int, start: int, tile: Any) -> tuple[slice, _Genotypes]:
        """Where the members of the piece ``number`` are, and their genotypes in the block's ``tile``, whose first column is ``start``."""
        here = slice(*self._pieces.bounds[number : number + 2])
        rows = self._group[self._pieces.members[here]] - start
        if rows.min() < 0 or rows.max() >= tile.host_codes.place.shape[0]:
            raise ValueError("a block's tile is not where the read's pieces place it")
        return here, genotypes_at(self._source, self._pieces, self._group, number, tile.host_codes, start)

    def passed(self) -> None:
        """A block is done for all chains of the read. The fit may be saved here, but not before a read that began in its middle has come farther."""
        if self.saves is not None and self._next > self._before_it:
            self.saves()

    def end(self) -> np.ndarray:
        """After the last block: the residuals [chains, n]. The log has a line where tables that traits go by had to be made again."""
        if next(self._ahead, None) is not None:
            raise ValueError("a read ends before its last block")
        (carried, _sums), self._under_way = self._under_way, None
        for residual, own, trait in zip(self._residuals, carried.T, self._owner):
            root = self.models[trait].root
            np.divide(own, root, out=residual, where=root > 0.0)
        again, seconds = map(sum, zip(*(tables.made_again() for tables in dict.fromkeys(own.tables for own in self._by_trait))))
        if again:
            timing("tables_again", seconds, pieces=again)
        self.reads += 1
        self._gather = None
        return self.residuals()

    def _tell(self, trait: int, here: slice, genotypes: _Genotypes) -> None:
        """What the records of a piece say of a yes/no ``trait`` about its reference."""
        (place, _chains), members = self._chains_of(trait), self._pieces.members[here]
        if trait not in self._asked:
            self._asked[trait] = Asked.about(self._about[trait], self._covariates_of(trait))
        found = terms_of(genotypes.codes, self._asked[trait]).of(genotypes.record, self._sign[members])
        self._squares[place][members] = found.square
        for into, name in zip(self._own[trait], OWN_TERMS, strict=True):
            into[members] = getattr(found, name)
        self._told[trait][here] = True
        if self._told[trait].all():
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
        first = 0 if size == width else int(_keys(self._streams[:1], number + (1 << 63))[0]) % size
        ends = sorted({0, *range(first, width, size), width})
        return [slice(*own) for own in zip(ends, ends[1:])]

    def _cut_anew(self, number: int, width: int) -> bool:
        """In how many parts the piece ``number`` of so many members is taken from now on. Whether it is to be taken again now."""
        (asked, took), self._last = self._last, np.zeros_like(self._last)
        if not self._about or not self.settling:
            return False
        if finer := np.any(took < _FEW * asked) and width > _SMALLEST * self.cuts[number]:
            self.cuts[number] *= 2
        elif np.all(took > _MOST * asked):
            self.cuts[number] = max(self.cuts[number] // 2, 1)
        return bool(finer)

    def _take(self, number: int, members: np.ndarray, found: np.ndarray) -> None:
        """A piece is done: the sums ``found`` [chains, ``SUMS`` and then the law's numbers, members]."""
        self._moved = number + 1
        if self._gather is None:
            launch(_add_up, found, self._sets, members, self.sums)
            self.visits[members] += self._passes
        else:
            of_sets = np.zeros((self._each.size, *found.shape[1:]))
            for one, into in zip(found, self._sets):
                of_sets[into] += one
            self._gather(number, members, of_sets)
