"""Samples from the posterior of the effects, by Gibbs sweeps over the pieces of ``piece_sweeps``.

A chain has its trait's ``Model`` and its own effects, noise and overall size of the effects. At a piece one product with its genotypes
gives every chain its records' x_j'r. Then each chain goes through the piece's members several times and draws each effect from its law given all others, its node summed
over; the steps come off by the piece's table of correlations, less what the covariates explain of them (``_loads``): two records that follow the same ancestry aren't linked
beside it. In a table every person counts by their weight in the trait it belongs to, as they do in the residuals: by other links a chain's steps would not come off, and it can grow without end. So where
people count otherwise than before, the next read makes the trait's table again. Traits in which all people count alike have one together. One pass over the people moves all residuals
and brings the next piece's products (``handed_over``). So the residual is that of the effects as they
are held, and what the table rounds away is gone at the piece's next product. These products are most of a read, and in single precision: what that rounds in x_j'r is far below the spread that the
people's noise gives it.

Those of yes/no traits are a kind of their own (``yes_no_chains``)."""
from __future__ import annotations

import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from functools import cached_property
from itertools import zip_longest
from typing import Any, NamedTuple

import numba
import numpy as np

from sv_pgs.compiled import compiled
from sv_pgs.covariates import Adjusted
from sv_pgs.effect_law import OwnColumns
from sv_pgs.lanes import LANES
from sv_pgs.fit_journal import midway
from sv_pgs.host_kernels import all_workers, in_turns, launch
from sv_pgs.memory_broker import HOST, begin, current_broker
from sv_pgs.piece_sweeps import _UNIT, PIECE, Pieces, _Genotypes, _Tables, _seen, _tables, genotypes_at, make_ready, shares_of
from sv_pgs.progress import timing
from sv_pgs.shared_rows import PEOPLE, SharedRows, handed_over
from sv_pgs.side_by_side import BlockWork, looking
from sv_pgs.visits import BLOCK, KINDS, LOTS, SUMS, WORD, Law, Laws, draw, laid, links
from sv_pgs.yes_no_terms import Reference


@compiled(nogil=True)
def _add_up(found, sets, members, sums):
    """What each chain has ``found`` [chains, quantities, members of the piece] comes to that of its set, of ``sets``, in ``sums`` [sets, quantities, members]."""
    for chain in range(found.shape[0]):
        for quantity in range(found.shape[1]):
            for j in range(members.shape[0]):
                sums[sets[chain], quantity, members[j]] += found[chain, quantity, j]


def _keys(streams: np.ndarray, number: int) -> np.ndarray:
    """A seed for each chain at the piece ``number``, out of its stream for this read: what SplitMix64 gives at that place (Steele, Lea and Flood 2014), in whole numbers of 64 bits. The three odd
    numbers and the shifts by 30, 27 and 31 bits are that generator's own: 0x9e3779b97f4a7c15, 0xbf58476d1ce4e5b9 and 0x94d049bb133111eb. A seed is the upper 32 bits."""
    mixed = streams + np.uint64((number + 1) * 0x9E3779B97F4A7C15 % 2**64)
    mixed = (mixed ^ (mixed >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    mixed = (mixed ^ (mixed >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return ((mixed ^ (mixed >> np.uint64(31))) >> np.uint64(32)).astype(np.int64)


def _loads(genotypes: _Genotypes, along: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, ...]:
    """How much of each member's standard deviation, with the people's ``weights`` [n], goes along each of the covariates' directions; the share of its variance that they leave; the root of its sum of squares
    about its mean, and its sum over the root of the people's. ``along`` [n, 1 + k]: the weights, and their roots times the k directions (``Adjusted.directions_among``). Two members' correlation beside the
    covariates is what the table of these weights has, less the product of their loads, over the roots of
    those shares."""
    codes, counted, count = genotypes.codes, weights[:, None], float(weights.sum())
    products = codes.back(along)
    spread = codes.back_squared(counted)[:, 0] - np.square(products[:, 0]) / count
    varies = spread > count * np.finfo(np.float64).eps
    loads = products[:, 1:] * np.where(varies, 1.0 / np.sqrt(np.where(varies, spread, 1.0)), 0.0)[:, None]
    # A member that the covariates explain altogether has squares of about 0, and so no pull on the others, whatever is left of it here.
    left = np.maximum(1.0 - np.square(loads).sum(axis=1), _UNIT)
    size, middle = np.where(varies, np.sqrt(np.where(varies, spread, 1.0)), 0.0), products[:, 0] / np.sqrt(count)
    return loads[genotypes.record].astype(np.float32), left[genotypes.record], size[genotypes.record], middle[genotypes.record]


@compiled(nogil=True)
def _by_record(record, signs, steps, found):
    """found [record, chain] += the ``steps`` [chain, member] of a record's members with their signs."""
    for j in range(record.shape[0]):
        for chain in range(steps.shape[0]):
            found[record[j], chain] += signs[j] * steps[chain, j]


@compiled(nogil=True)
def _along(steps, signs, loads, sizes, middles, chains, found):
    """found [direction, chain] = how far the ``steps`` [chain, member] of the ``chains`` go along each of the directions that their covariates explain: the people's mean, then those of the ``loads``.
    The step of a member that doesn't vary among the people, whose size is 0, is 0 afterwards: what it adds to each of them is what goes off with their mean, and only the rounding would reach the others."""
    own = np.empty(1 + loads.shape[1])
    for chain in chains:
        own[:] = 0.0
        for j in range(steps.shape[1]):
            if sizes[j] == 0.0:
                steps[chain, j] = 0.0
                continue
            step = steps[chain, j] * signs[j]
            own[0] += step * middles[j]
            for c in range(loads.shape[1]):
                own[1 + c] += step * sizes[j] * np.float64(loads[j, c])
        for c in range(own.shape[0]):
            found[c, chain] = own[c]


@compiled(parallel=True, nogil=True)
def _clear(residuals, chains, along, root):
    """What rounding has left along the covariates in the residuals of the ``chains`` comes off: along the ``root`` of the people's weights, whose squares are the first column ``along`` the covariates
    (``_loads``), then along their directions. Whoever has no weight has no residual."""
    count = 0.0
    for i in range(root.shape[0]):
        count += along[i, 0]
    for place in numba.prange(chains.shape[0]):
        residual, own = residuals[chains[place]], np.zeros(along.shape[1])
        for i in range(residual.shape[0]):
            if root[i] > 0.0:
                each = residual[i] / root[i]
                for c in range(own.shape[0]):
                    own[c] += along[i, c] * each
        own[0] /= count
        for i in range(residual.shape[0]):
            if root[i] > 0.0:
                taken = 0.0
                for c in range(own.shape[0]):
                    taken += along[i, c] * own[c]
                residual[i] -= taken / root[i]


class Model(NamedTuple):
    """A trait as its chains begin, all by record in the fit's own order: ``root`` W^1/2 and ``residual`` W^1/2 (z - X m - C g) [n], m the ``effect`` where they begin at one, F with F F' = (C'W C)^+
    for its covariates ``adjusted``, the ``squares`` ||x_j||^2 and its ``law``. A yes/no trait's likelihood is written about its ``reference``, and its squares come from the reads. Chains only read
    these arrays, so fits that have some of them in common share them."""

    adjusted: Adjusted
    root: np.ndarray
    residual: np.ndarray
    factor: np.ndarray
    squares: np.ndarray | None
    law: Law
    effect: np.ndarray | None = None
    reference: Reference | None = None

    @classmethod
    def yes_no(cls, adjusted: Adjusted, reference: Reference, law: Law) -> Model:
        """A yes/no trait without effects."""
        reference = reference.in_steps(adjusted.own)
        residual, = reference.residuals(adjusted.own, reference.predictor[None])
        return cls(adjusted, np.sqrt(reference.weights), residual, reference.factor, None, law, reference=reference)


def chains_bytes(chains: int, members: int, samples: int, nodes: int, numbers: int = 0, drawing: int | None = None) -> int:
    """The host's bytes of ``chains`` of one trait, beside its ``Model``, the laws they are told of and the sums of their sets. Each holds its effects and of every person its residual, in a read also the
    carried one in single precision and, as it begins or ends, the residual once more (``_OneSet``); and what it finds at a piece, also for ``numbers`` of the law. The piece's
    terms under each node, what was seen of the nodes and what else a member has there (``visits``) are there once for each processor, or in their place so many bytes ``drawing`` a member; and its
    correlations within its block at most once for each chain."""
    single, double, piece = np.dtype(np.float32).itemsize, np.dtype(np.float64).itemsize, min(PIECE, members)
    of_people = single * len(("carried",)) + double * len(("residual", "weighted by person"))
    at_piece = double * (len(SUMS) + numbers + len(("square", "step", "effect"))) + single * BLOCK
    once = ("middle", "start", "own", "per", "acting", "resting", "drawn", "least", "moved", "step", "over", *SUMS, *LOTS), ("unit", "precise", "node", "linked")
    on_processor = single * ((KINDS + 2) * (nodes + LANES) + len(once[0])) + double * len(once[1]) if drawing is None else drawing
    return chains * (single * members + of_people * samples + at_piece * piece) + min(chains, all_workers()) * on_processor * piece


def averaging_bytes(sets: int, members: int) -> int:
    """The host's bytes of the sums of ``sets`` of chains, in whose place their averages come at the end (``last_averages``), and of the visits that one set's are divided by."""
    return np.dtype(np.float64).itemsize * (sets * len(SUMS) + 1) * members


def explained_bytes(members: int, covariates: int, samples: int) -> int:
    """The host's bytes of what one set of ``covariates`` explains of each member (``_loads``), the loads filled up to whole lanes, and of who may trade places beside it (``links``); and of the
    directions of the covariates between the ``samples``, also as they are taken off, by themselves and once more beside other traits' (``_OneSet``)."""
    row, lanes = np.dtype(np.int64).itemsize + np.dtype(np.uint64).itemsize * -(-min(PIECE, members) // WORD), -(-covariates // LANES) * LANES
    single, double = np.dtype(np.float32).itemsize, np.dtype(np.float64).itemsize
    of_people = double * (1 + covariates) + len(("own", "beside others")) * single * (len(("weight", "mean")) + lanes)
    return members * (single * lanes + double * len(("left", "size", "middle")) + row) + samples * of_people


_HELD = ("effect", "sums", "sizes", "visits")


Gather = Callable[[int, np.ndarray, np.ndarray, np.ndarray], None]


def one_read(_source: Any, wanted: list[tuple[PieceChains, np.ndarray, Sequence[int] | None, Gather | None]]) -> BlockWork:
    """A read for each of ``wanted``, with what its ``PieceChains.begin`` takes, all in one read of the genotypes."""
    for chains, noise, pieces, gather in wanted:
        chains.begin(noise, pieces, gather)
    sets = [own[0]._set_of(own) for own in _alike([chains for chains, *_rest in wanted])]

    def block(start: int, _stop: int, tile: Any, _shared: dict, _rows: dict) -> None:
        make_ready([asked for own in sets for asked in own.coming(start, tile)])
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
        directions = adjusted.directions_among(weights)
        self.tables, self.weights, self.everybody = tables, weights, adjusted.everybody
        self._along = np.hstack([weights[:, None], np.sqrt(weights)[:, None] * directions])
        self.lanes, broker = -(-directions.shape[1] // LANES) * LANES, current_broker()
        if broker is not None:
            broker.reserve(HOST, explained_bytes(members, self.lanes, weights.size), "what covariates explain of each record, and its partners beside them").release_with(self)
        self.load = np.zeros((members, self.lanes), dtype=np.float32)
        self.left, self._size, self._middle = np.empty(members), np.empty(members), np.empty(members)
        # Each person's weight, and behind it what comes off a carried residual for each step along the mean and the directions.
        self.people = np.zeros((weights.size, len(("weight", "mean")) + self.lanes), dtype=np.float32)
        self.people[:, 0], self.people[:, 1], self.people[:, 2 : 1 + self._along.shape[1]] = weights, weights / np.sqrt(weights.sum()), self._along[:, 1:]
        self.links: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def at(self, number: int, here: slice, genotypes: _Genotypes, table: np.ndarray) -> None:
        """The loads and partners of the members of the piece ``number``, whose correlations are the ``table``, are there afterwards."""
        if number not in self.links:
            load, self.left[here], self._size[here], self._middle[here] = _loads(genotypes, self._along, self.weights)
            self.load[here, : load.shape[1]], self.links[number] = load, links(table, load, self.left[here])

    def along(self, here: slice, signs: np.ndarray, steps: np.ndarray, chains: np.ndarray, found: np.ndarray) -> None:
        """How far the ``steps`` [chain, member] of the ``chains``, whose people count so, go along what the covariates explain, in ``found`` [direction, chain]. Those of members that don't vary among
        these people are 0 afterwards."""
        _along(steps, signs, self.load[here], self._size[here], self._middle[here], chains, found)

    def clear(self, residuals: np.ndarray, chains: np.ndarray) -> None:
        """The ``residuals`` [chain, n] of the ``chains`` keep nothing of the covariates that rounding has left."""
        launch(_clear, residuals, chains, self._along, np.sqrt(self.weights))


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
        by_trait = [own for fit in fits for own in fit.weighed]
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
    """How a piece's members lie to each other for the chains of a set: the ``tables`` of ``_Common`` [tables, members, members], and by set of people the covariates' ``loads``, what these have ``left`` of each member, and
    who may trade places: ``linked`` from ``ends`` [sets + 1] on, and their ``partners`` (``links``)."""

    tables: np.ndarray
    loads: np.ndarray
    left: np.ndarray
    linked: np.ndarray
    ends: np.ndarray
    partners: np.ndarray

    @classmethod
    def at(cls, common: _Common, number: int, here: slice, genotypes: _Genotypes) -> _Lies:
        width = here.stop - here.start
        tables, loads = np.empty((len(common.tables), width, width), dtype=np.int16), np.zeros((len(common.weighed), width, int(common.lanes.max())), dtype=np.float32)
        for source, into in zip(common.tables, tables):
            source.lay(number, into)
        for own, among, load in zip(common.weighed, common.among.tolist(), loads):
            own.at(number, here, genotypes, tables[among])
            load[:, : own.lanes] = own.load[here]
        linked, partners = zip(*(own.links[number] for own in common.weighed))
        return cls(tables, loads, np.stack([own.left[here] for own in common.weighed]), np.concatenate(linked), np.cumsum([0, *map(len, linked)]), np.stack(partners))


class _Ready(NamedTuple):
    """What the draws of a piece take that is only looked up or worked out record by record. It depends on no other piece of the read, so it can be made while one before is at work."""

    signs: np.ndarray
    laws: Laws
    effect: np.ndarray
    keys: np.ndarray

    @classmethod
    def of(cls, fits: Sequence[PieceChains], common: _Common, number: int) -> _Ready:
        members = fits[0]._pieces.members[slice(*fits[0]._pieces.bounds[number : number + 2])]
        laws = Laws(*common.laid, *map(np.stack, zip(*(law.at(members) for fit in fits for law in fit.laws.values()))))
        effect, keys = np.concatenate([fit.effect.take(members, axis=1) for fit in fits]), np.concatenate([_keys(fit._streams, number) for fit in fits])
        return cls(fits[0]._sign[members], laws, effect, keys)


class _OneSet:
    """The chains of ``fits``, one or several, as one set for a read that all of them have begun. What a step changes for all people is in one array, of which each fit has its columns: so one
    product serves a piece for all of them, and no processor waits while another fit's few chains are drawn. Each chain has the same bits whatever stands beside it.

    A helper has the processor that the loops leave free (``one_processor_free``): while the residuals move for one piece, the fits take what it has found and the next one gets ``_Ready``. It has nothing
    to do at any other time, for the draws may have every processor."""

    def __init__(self, fits: Sequence[PieceChains]) -> None:
        self._fits, self._commons = list(fits), dict[tuple[int, ...], _Common]()
        weighed = list(dict.fromkeys(own for fit in fits for own in fit.weighed))
        # Here, for a block's tables are made before its first piece moves.
        if any(own.tables.pieces.key != fits[0]._pieces.key for own in weighed):
            raise RuntimeError("the tables of correlations are those of other pieces than the read goes by")
        ends = np.cumsum([0, *(fit.model_count for fit in fits)]).tolist()
        self._chains = [np.arange(*own) for own in zip(ends, ends[1:])]
        self._which = np.concatenate([np.array([weighed.index(own) for own in fit.weighed], dtype=np.int64)[fit._owner] for fit in fits])
        widest = max(own.people.shape[1] for own in weighed)
        self._people = weighed[0].people[:, None] if len(weighed) == 1 else np.stack([np.pad(own.people, ((0, 0), (0, widest - own.people.shape[1]))) for own in weighed], axis=1)
        self._carried = np.empty((self._people.shape[0], self._which.size), dtype=np.float32)
        for fit, own in zip(fits, self._chains):
            fit._laid_into(self._carried[:, own[0] : own[-1] + 1])
        order = sorted(frozenset[int]().union(*(fit._moving for fit in fits)))
        self._movers = {number: tuple(at for at, fit in enumerate(fits) if number in fit._moving) for number in order}
        self._then = {number: then for number, then in zip(order, order[1:]) if self._movers[number] == self._movers[then]}
        """The piece that the same fits move next, in the same block or a later one."""
        self._products: np.ndarray | None = None
        """Of the piece that moves next, where the one before has brought them."""
        self._ready: _Ready | None = None
        self._helper = ThreadPoolExecutor(1, thread_name_prefix="next-piece")
        begin(self._helper, int).result()  # so that it is there before a piece moves: a machine may have no room for one more thread

    def coming(self, start: int, tile: Any) -> list[tuple[_Tables, int]]:
        """The next block, whose first column is ``start``, is the one to go ``through`` now. What has to be ready before: some tables and a piece."""
        self._block, = {fit._of_block() for fit in self._fits}
        for number in self._block:
            self._fits[0]._there(number, start, tile)
        return [(own.tables, number) for fit in self._fits for own in fit.weighed for whole in [own.tables.coming(self._block)] for number in self._block if whole or number in fit._moving]

    def through(self, start: int, tile: Any) -> Iterator[int]:
        """The block that is ``coming``, piece by piece: the number of each, moved or not, when it is done."""
        for number in self._block:
            if number in self._movers:
                self._sweep_those(self._movers[number], number, start, tile)
            yield number

    def _sweep_those(self, movers: tuple[int, ...], number: int, start: int, tile: Any) -> None:
        """A piece that only the fits ``movers`` move in this read, or all."""
        fits, chains = [self._fits[at] for at in movers], np.concatenate([self._chains[at] for at in movers])
        (here, genotypes), products, ready = fits[0]._there(number, start, tile), self._products, self._ready
        self._products = self._ready = None
        if movers not in self._commons:
            self._commons[movers] = _Common.each_other(fits)
        common, directions, then = self._commons[movers], self._people.shape[2] - 1, self._then.get(number)
        if products is None:
            products = handed_over(None, np.zeros((0, chains.size)), genotypes.codes, self._carried, chains, self._people, self._which, np.zeros((directions, chains.size), dtype=np.float32))
        effect, steps, found, pairs = self._drawn(fits, common, number, here, genotypes, _Ready.of(fits, common, number) if ready is None else ready, products)
        members = fits[0]._pieces.members[here]
        signs, along = fits[0]._sign[members], np.zeros((directions, chains.size), dtype=np.float32)
        of_records = np.zeros((genotypes.codes.place.size, chains.size))
        for place, own in enumerate(common.weighed):
            own.along(here, signs, steps, np.flatnonzero(common.covered[common.owner] == place), along)
        _by_record(genotypes.record, signs, steps, of_records)
        after, helped = fits[0]._at_hand(then, genotypes.codes, start, tile), list[Future[_Ready | None]]()

        def beside() -> _Ready | None:
            for fit, its in zip(fits, common.of):
                fit._take(number, members, effect[its], found[its], pairs[its])
            return None if then is None else _Ready.of(fits, common, then)

        # The fits take their effects when nothing can keep the residuals from moving any more: a read that breaks off has moved a piece or it hasn't.
        brought = handed_over(
            genotypes.codes, of_records, after, self._carried, chains, self._people, self._which, along, lambda: helped.append(begin(self._helper, beside)),
        )
        self._ready, self._products = helped[0].result(), None if after is None else brought

    def _drawn(
        self, fits: Sequence[PieceChains], common: _Common, number: int, here: slice, genotypes: _Genotypes, ready: _Ready, products: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The passes of every chain of the ``fits`` over a piece, with their ``products`` [records, chains]: its members' effects and how far each went [chains, members], and the sums over the
        passes that count, those of the products of slopes without members where no fit has columns (``draw``)."""
        lies, members, effect = _Lies.at(common, number, here, genotypes), fits[0]._pieces.members[here], ready.effect
        squares = np.stack([values[members] for fit in fits for values in fit._squares])[common.owner]
        steps, found = effect.astype(np.float64), np.empty((len(effect), len(SUMS) + fits[0]._numbers, members.size))
        numbers, columns = fits[0]._numbers, fits[0]._columns
        if columns is None:
            rows, pairs = np.zeros((len(common.covered), members.size, 0)), np.zeros((len(effect), 0, numbers, numbers))
        else:
            rows = np.stack([own for fit in fits for own in [fit._columns[members]] * len(fit.models)])
            pairs = np.zeros((len(effect), members.size, numbers, numbers + 2 * rows.shape[2]))
        self._draw(fits, common, members, genotypes.record, lies, ready, squares, products, steps, found, rows, pairs)
        return effect, steps, found, pairs

    def _draw(
        self, fits: Sequence[PieceChains], common: _Common, _members: np.ndarray, record: np.ndarray, lies: _Lies, ready: _Ready, squares: np.ndarray, products: np.ndarray, steps: np.ndarray, found: np.ndarray,
        rows: np.ndarray, pairs: np.ndarray,
    ) -> None:
        """The loop that ``_drawn`` is there for, in the effects that are ``ready`` and in ``steps``, ``found`` and ``pairs``."""
        (signs, laws, effect, keys), sides = ready, np.concatenate([fit._sides for fit in fits])
        with in_turns(len(effect)):
            launch(
                draw, products, record, signs, lies.tables, common.among, lies.loads, common.lanes, lies.left, lies.linked, lies.ends, lies.partners, laws, common.owner, common.covered, common.sizes, squares,
                common.noise, fits[0]._before, fits[0]._passes, keys, sides, effect, steps, found, rows, pairs,
            )


class PieceChains:
    """Chains of the traits' ``models`` over ``source``'s genotypes in ``pieces``, with a parabola as each one's likelihood: that of a measured trait, or of a yes/no one as the fit left it that searched for its prior.
    ``group``, ``sign``: each member's column and its sign there. A read of them is ``one_read``: ``begin``, the pieces of each block (``_OneSet``), and ``end``, the residuals.

    ``names`` [chains, 2]: each one's trait and its number among the trait's chains. With the ``seed`` they alone decide its random numbers, so a trait's chains are the same to
    the bit whatever stands beside them. ``sets``: the set of sums that each adds to. At a visit a chain goes ``before`` times through a piece's members and then ``passes`` times
    more, which count. ``laws`` [trait]: at first the ``Model``'s, with an entry for the slope in each of ``numbers`` once a law has rates; they may be others at every read.

    All chains that read from one ``source`` have the tables together where their people have the same weights, whichever fit they belong to; with the same covariates also what these explain of each
    record and the partners beside them (``_Weighed``). Those that ask for the same read also go through its pieces as one set where they can.

    ``paired``: chains 2m and 2m + 1, which have an even number and the next one, take the random numbers of the first, the second one with the normal numbers' signs turned. Each has its exact law, but
    what one has too much the other tends to have too little, so an average over both is nearer to the truth than one over two free chains. They aren't independent: whatever tells an average's error
    from how far chains differ has to take a pair as one, and so both add to one set."""

    yes_no = False
    """Whether each record's effect has a likelihood of its own, written about a ``Reference`` (``yes_no_chains.YesNoChains``)."""

    _bytes = staticmethod(chains_bytes)

    def __init__(
        self, source: Any, pieces: Pieces, group: np.ndarray, sign: np.ndarray, models: Mapping[int, Model], *, names: np.ndarray, sets: Sequence[int], passes: int, seed: int, before: int = 0,
        numbers: int = 0, paired: bool = False, columns: OwnColumns | None = None,
    ) -> None:
        self._names, self._sets, self.model_count = np.asarray(names, dtype=np.int64), np.asarray(sets, dtype=np.int64), len(names)
        if self._names.shape != (self.model_count, 2) or self._sets.shape != (self.model_count,) or np.unique(self._names, axis=0).shape[0] != self.model_count:
            raise ValueError(f"{self.model_count} chains need a name of their own and a set of sums each")
        traits, self._owner = np.unique(self._names[:, 0], return_inverse=True)
        if traits.tolist() != sorted(models):
            raise ValueError(f"the chains are of the traits {traits.tolist()}, and there are models of {sorted(models)}")
        self.models = [models[trait] for trait in traits.tolist()]
        """Each trait's, the traits in rising order."""
        if any((model.reference is not None) is not self.yes_no for model in self.models):
            raise ValueError("traits whose likelihood is written about a reference have chains of their own")
        self.laws = {trait: models[trait].law for trait in traits.tolist()}
        members, people, broker = pieces.members.size, self.models[0].root.size, current_broker()
        if broker is not None:
            nodes = max(law.grid.shape[1] for law in self.laws.values())
            broker.reserve(HOST, self._bytes(self.model_count, members, people, nodes, numbers), "the chains of effects").release_with(self)
        self._numbered, self._sides = self._names, np.ones(self.model_count, dtype=np.float32)  # whose random numbers each takes, and the sign of its normal ones
        if paired:
            first = self._names[::2]
            if np.any(first[:, 1] % 2) or not np.array_equal(self._names[1::2], first + [0, 1]) or not np.array_equal(self._sets[::2], self._sets[1::2]):
                raise ValueError("a pair is two chains of one trait beside each other, with an even number and the next one, that add to one set")
            self._numbered, self._sides[1::2] = np.repeat(first, 2, axis=0), -1.0
        self._source, self._pieces, self._group, self._sign = source, pieces, np.asarray(group, dtype=np.int64), np.asarray(sign, dtype=np.float64)
        self._covariates = np.ascontiguousarray(self.models[0].adjusted.values, dtype=np.float64)
        self._residuals, self.effect = np.empty((self.model_count, people)), np.zeros((self.model_count, members), dtype=np.float32)
        for residual, effect, model in zip(self._residuals, self.effect, (self.models[own] for own in self._owner)):
            residual[:] = model.residual
            if model.effect is not None:
                effect[:] = model.effect
        self.sizes = np.zeros(self.model_count)
        self._each = np.bincount(self._sets)  # how many chains a set has
        self._gather: Gather | None = None
        self._before, self._passes, self._numbers, self._seed, self.reads = before, passes, numbers, seed, 0
        self._columns = columns  # the records' own, where the products of their slopes are wanted (``draw``)
        # Within a read: the residuals as its pieces leave them, the pieces that had moved where it began in the middle, those that have by now, and what may save the fit after a block.
        self._under_way: np.ndarray | None = None
        self._before_it, self._moved = 0, 0
        self._midway: tuple[np.ndarray, np.ndarray] | None = None
        self.saves: Callable[[], None] | None = None
        self.weighed: list[_Weighed | None] = [None] * len(models)
        """What each trait's people say of the members by the weights that they have, None before a read. Chains of the same traits can take it over: it is made again only where the weights are others by the next read."""
        self._squares = [np.zeros(members) if model.squares is None else model.squares for model in self.models]

    @staticmethod
    def _set_of(fits: list[Any]) -> _OneSet:
        """What takes these ``fits``, which go together, through a read."""
        return _OneSet(fits)

    def _chains_of(self, trait: int) -> tuple[int, np.ndarray]:
        """The place of a ``trait``, and which chains are its."""
        place = list(self.laws).index(trait)
        return place, np.flatnonzero(self._owner == place)

    @cached_property
    def sums(self) -> np.ndarray:
        """[sets, ``SUMS`` and then the law's numbers, members]. Made when a read first adds to them: beside few chains they are most of what a trait holds."""
        return np.zeros((self._each.size, len(SUMS) + self._numbers, self.effect.shape[1]))

    @cached_property
    def visits(self) -> np.ndarray:
        """[members]: how often each chain has added a member's laws to the sums of its set."""
        return np.zeros(self.effect.shape[1], dtype=np.int64)

    def restart(self) -> None:
        """The sums begin again: what came before was the way there."""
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

    def resize(self, factors: np.ndarray, residuals: np.ndarray) -> None:
        """Every chain's effects times its factor c, and the variances they are drawn from times c^2. ``residuals`` [chains, n]: what the effects then leave of the target. They come from
        the effects and not from the residuals before, whose rounding a large factor would make as large as a score."""
        factors = np.asarray(factors, dtype=np.float64)
        self.sizes += 2.0 * np.log(factors)
        for effect, factor in zip(self.effect, factors, strict=True):
            effect[:] = effect * factor
        self._residuals[:] = residuals

    def measured(self, targets: np.ndarray) -> np.ndarray:
        """r'r, e'e and e'target of each chain [3, chains], where its effects explain e = target - r, with ``targets`` [trait][n]: they give the noise, and what a factor of the effects changes.
        e'e is added up by itself. As a difference of the other sums it would be their rounding where the effects are next to nothing, and could lie below 0."""
        sums = []
        for residual, trait in zip(self._residuals, self._owner):
            target = targets[trait]
            explained = target - residual
            sums.append([np.einsum("i,i", residual, residual), np.einsum("i,i", explained, explained), np.einsum("i,i", explained, target)])
        return np.transpose(sums)

    def rounds(self, share: int) -> list[range]:
        """The pieces in ``share`` sets, or as many as there are pieces, each spread over the whole genome: a learner that moves one of them a read (``begin``) has moved all
        after as many reads as there are sets."""
        pieces = len(self._pieces.bounds) - 1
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
        """All that chains of the same names, seed and laws need to ``go_on`` elsewhere to the bit, as it stands until the next read or, within one, until its next block."""
        found = {name: getattr(self, name) for name in _HELD if name in vars(self)} | {"sides": self._sides}
        if self._under_way is not None:
            found["midway"] = np.array(self._next), self._under_way
        return {"residuals": self.residuals(), "reads": np.array(self.reads), **found}

    def go_on(
        self, residuals: np.ndarray, reads: int, midway: tuple[np.ndarray, np.ndarray] | None = None, sides: np.ndarray | None = None, **held: np.ndarray,
    ) -> None:
        """From what others ``held``. ``midway``: they were within a read. The next one, asked for as that one was, begins after the pieces that it had moved."""
        if sides is not None and not np.array_equal(sides, self._sides):
            raise ValueError("chains in pairs can't go on from single ones, nor the other way round: they would have other random numbers")
        self._midway = midway
        self._residuals[:], self.reads = residuals, int(reads)
        self.restart()
        for name, values in held.items():
            getattr(self, name)[:] = values

    def _weigh_anew(self) -> None:
        """Every trait goes by the weights that its people have now. What it went by before is given back first, unless another still does, here or in other chains on the source."""
        in_use = self._source.kept().setdefault((_Weighed, self._pieces.key), weakref.WeakSet())
        weights = [np.square(model.root) for model in self.models]
        self.weighed = [None if own is None or not np.array_equal(own.weights, now) else own for own, now in zip(self.weighed, weights, strict=True)]
        for trait in [trait for trait, own in enumerate(self.weighed) if own is None]:
            adjusted, now = self.models[trait].adjusted, weights[trait]
            # The same covariates are one array for everybody (``shared_covariates``), whoever has the trait.
            found = next((own for own in in_use if own.everybody is adjusted.everybody and np.array_equal(own.weights, now)), None)
            if found is None:
                found = _Weighed(_tables(self._source, self._pieces, shares_of(now)), now, adjusted, self.effect.shape[1])
                in_use.add(found)
            self.weighed[trait] = found

    def goes_with(self, other: PieceChains) -> bool:
        """Whether both can go through a piece as one set: the same kind of traits, the same members, passes, numbers of the law and count of columns, and covariates from one array."""
        own, its = (
            (chains._pieces.key, chains._before, chains._passes, chains._numbers, None if chains._columns is None else chains._columns.shape[1]) for chains in (self, other)
        )
        return self.yes_no is other.yes_no and own == its and all(
            getattr(self, name) is getattr(other, name) or np.array_equal(getattr(self, name), getattr(other, name)) for name in ("_group", "_sign", "_covariates")
        )

    def begin(self, noise: np.ndarray, pieces: Sequence[int] | None = None, gather: Gather | None = None) -> None:
        """A read begins, each chain at its ``noise``. Only ``pieces`` move, or all of them; the effects of the others stay in the residuals.

        ``gather`` takes what the sums and the visits else would count, after each piece: its number, its members, their part of the sums and that of the products of slopes, over this read alone.

        Where the read before broke off, for want of memory say, this is the same one, asked for again (``side_by_side``): it goes on after the last piece that moved."""
        self._gather = gather
        if self._under_way is not None:
            self._midway, self._under_way = (np.array(self._moved), self._under_way), None
        self._streams = np.array([np.random.SeedSequence([self._seed, trait, chain, self.reads]).generate_state(1, np.uint64)[0] for trait, chain in self._numbered.tolist()], dtype=np.uint64)
        self._weigh_anew()
        self._noise, self._ahead, self._next = np.array(noise, dtype=np.float64), iter(self._pieces.of_block), 0
        self._moving = frozenset(range(len(self._pieces.bounds) - 1) if pieces is None else pieces)
        self._before_it = 0 if self._midway is None else int(self._midway[0])
        if self._before_it:
            self._moving = frozenset(piece for piece in self._moving if piece >= self._before_it)
        self._moved = self._before_it

    def _laid_into(self, carried: np.ndarray) -> None:
        """The weighted residuals with which the read goes on, by person: ``carried`` [n, chains] has them now, and gets what its pieces make of them."""
        if self._midway is None:
            roots = np.stack([model.root for model in self.models])
            # A block of people at a time: so what is read by chain and written by person stays in the caches.
            for first in range(0, len(carried), PEOPLE):
                here = slice(first, first + PEOPLE)
                carried[here] = (roots[:, here][self._owner] * self._residuals[:, here]).T
        else:
            _moved, carried[:] = self._midway
        self._under_way, self._midway = carried, None

    def looks_at(self, number: int) -> np.ndarray | None:
        """The columns of block ``number`` that this read's pieces have, None where all of them move or get their tables (``BlockWork``)."""
        first = sum(self._pieces.of_block[:number])
        block = range(first, first + self._pieces.of_block[number])
        if len(self._moving) == len(self._pieces.bounds) - 1 or any(own.tables.coming(block) for own in self.weighed):
            return None
        here = [piece for piece in block if piece in self._moving]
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

    def _at_hand(self, number: int | None, beside: SharedRows, start: int, tile: Any) -> SharedRows | None:
        """The records of the piece ``number``, which moves later than the block's piece with the records ``beside``: one of this block's too, or of a later block's where a read has come by it before and
        both lie in the same codes."""
        if number is None:
            return None
        if number < self._next:
            return self._there(number, start, tile)[1].codes
        known = _seen(self._source, self._pieces).get(number)
        return None if known is None or known.codes.packed is not beside.packed else known.codes

    def passed(self) -> None:
        """A block is done for all chains of the read. The fit may be saved here, but not before a read that began in its middle has come farther."""
        if self.saves is not None and self._next > self._before_it:
            self.saves()

    def end(self) -> np.ndarray:
        """After the last block: the residuals [chains, n]. The log has a line where tables that traits go by had to be made again."""
        if next(self._ahead, None) is not None:
            raise ValueError("a read ends before its last block")
        carried, self._under_way = self._under_way, None
        for residual, own, trait in zip(self._residuals, carried.T, self._owner):
            root = self.models[trait].root
            np.divide(own, root, out=residual, where=root > 0.0)
        for place, own in enumerate(self.weighed):
            own.clear(self._residuals, np.flatnonzero(self._owner == place))
        again, seconds = map(sum, zip(*(tables.made_again() for tables in dict.fromkeys(own.tables for own in self.weighed))))
        if again:
            timing("tables_again", seconds, pieces=again)
        self.reads += 1
        self._gather = None
        return self.residuals()

    def _take(self, number: int, members: np.ndarray, effect: np.ndarray, found: np.ndarray, pairs: np.ndarray) -> None:
        """The ``effect`` [chains, members] that the draws of a piece left, and their sums, ``found`` [chains, ``SUMS`` and then the law's numbers, members] and ``pairs`` (``draw``)."""
        self.effect[:, members], self._moved = effect, number + 1
        if self._gather is None:
            _add_up(found, self._sets, members, self.sums)
            self.visits[members] += self._passes
        else:
            of_sets, products = np.zeros((self._each.size, *found.shape[1:])), np.zeros((self._each.size, *pairs.shape[1:]))
            for one, two, into in zip(found, pairs, self._sets):
                of_sets[into] += one
                products[into] += two
            self._gather(number, members, of_sets, products)
