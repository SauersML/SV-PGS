"""Samples from the posterior of the effects, by Gibbs sweeps over the pieces of ``piece_sweeps``.

A chain has its trait's ``Model`` and its own effects, noise and overall size of the effects. At a piece one product with its genotypes
gives every chain its records' x_j'r. Then each chain goes through the piece's members several times and draws each effect from its law given all others, its node summed
over; the steps come off by the piece's table of correlations, less what the covariates explain of them (``_loads``): two records that follow the same ancestry aren't linked
beside it. In a table every person counts by their weight in the trait it belongs to, as they do in the residuals: by other links a chain's steps would not come off, and it can grow without end. So where a
yes/no trait's likelihood is written anew and its people count otherwise, the next read makes its table again. Traits in which all people count alike have one together. One pass over the people moves all residuals
and brings the next piece's products (``handed_over``). So the residual is that of the effects as they
are held, and what the table rounds away is gone at the piece's next product. These products are most of a read, and in single precision: what that rounds in x_j'r is far below the spread that the
people's noise gives it.

A record's effect on a yes/no trait is drawn from the likelihood that it has by itself (``yes_no_terms``), at a noise of 1. What it is written about moves with the chains (``write_about``)."""
from __future__ import annotations

import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from functools import cached_property
from itertools import zip_longest
from typing import Any, NamedTuple

import numba
import numpy as np

from sv_pgs.compiled import compiled
from sv_pgs.covariates import Adjusted
from sv_pgs.lanes import LANES
from sv_pgs.fit_journal import midway
from sv_pgs.host_kernels import all_workers, in_turns, launch
from sv_pgs.memory_broker import HOST, begin, current_broker
from sv_pgs.piece_sweeps import _UNIT, PIECE, Pieces, _Genotypes, _Tables, _seen, _tables, genotypes_at, shares_of
from sv_pgs.progress import timing
from sv_pgs.shared_rows import PEOPLE, SharedRows, handed_over
from sv_pgs.side_by_side import BlockWork, looking
from sv_pgs.visits import BLOCK, KINDS, LOTS, OWN_TERMS, SUMS, WORD, Law, Laws, draw, laid, links, own_numbers, shared_by_chains
from sv_pgs.yes_no_terms import Asked, Reference, terms_of


LAYOUTS = 2
"""The chains that sample take turns between so many ways to cut the records into pieces (``PieceChains``), as those on a card do (``card_sampler.two_layouts``)."""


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
    """found [direction, chain] = how far the ``steps`` [chain, member] of the ``chains`` go along each of the directions that their covariates explain: the people's mean, then those of the ``loads``."""
    own = np.empty(1 + loads.shape[1])
    for chain in chains:
        own[:] = 0.0
        for j in range(steps.shape[1]):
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


def chains_bytes(chains: int, members: int, samples: int, nodes: int, numbers: int = 0) -> int:
    """The host's bytes of ``chains`` of one trait, beside its ``Model``, the laws they are told of and the sums of their sets. Each holds its effects and of every person its residual, in a read also the
    carried one in single precision and, as it begins or ends, the residual once more (``_OneSet``); and what it finds at a piece, also for ``numbers`` of the law. The piece's
    terms under each node, what was seen of the nodes and what else a member has there (``visits``) are there once for each processor, and its correlations within its block at most once for each chain."""
    single, double, piece = np.dtype(np.float32).itemsize, np.dtype(np.float64).itemsize, min(PIECE, members)
    of_people = single * len(("carried",)) + double * len(("residual", "weighted by person"))
    at_piece = double * (len(SUMS) + numbers + len(("square", "step", "effect"))) + single * BLOCK
    once = ("middle", "start", "own", "per", "acting", "resting", "drawn", "least", "moved", "step", "over", *SUMS, *LOTS), ("unit", "precise", "at rest", "to act", "node", "linked")
    on_processor = max(single * ((KINDS + 2) * (nodes + LANES) + len(once[0])) + double * len(once[1]), single * own_numbers(nodes, numbers))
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


Gather = Callable[[int, np.ndarray, np.ndarray], None]


def one_read(_source: Any, wanted: list[tuple[PieceChains, np.ndarray, Sequence[int] | None, Gather | None]]) -> BlockWork:
    """A read for each of ``wanted``, with what its ``PieceChains.begin`` takes, all in one read of the genotypes."""
    for chains, noise, pieces, gather in wanted:
        chains.begin(noise, pieces, gather)
    sets = [_OneSet(own) for own in _alike([chains for chains, *_rest in wanted])]

    def block(start: int, _stop: int, tile: Any, _shared: dict, _rows: dict) -> None:
        # All sets are at a piece before the next one comes, so what is kept of a piece is needed in one go.
        try:
            for _numbers in zip_longest(*(own.through(start, tile) for own in sets)):
                pass
        finally:  # a read that breaks off goes on after the last piece that its fits have
            wait([own.taking for own in sets])
        for own in sets:
            own.taking.result()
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
        """How far the ``steps`` [chain, member] of the ``chains``, whose people count so, go along what the covariates explain, in ``found`` [direction, chain]."""
        _along(steps, signs, self.load[here], self._size[here], self._middle[here], chains, found)

    def clear(self, residuals: np.ndarray, chains: np.ndarray) -> None:
        """The ``residuals`` [chain, n] of the ``chains`` keep nothing of the covariates that rounding has left."""
        launch(_clear, residuals, chains, self._along, np.sqrt(self.weights))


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
    relatives: np.ndarray
    passed: np.ndarray
    """``PieceChains.relate``'s of all chains [chains, places]."""
    partner: np.ndarray

    @classmethod
    def each_other(cls, fits: Sequence[PieceChains]) -> _Common:
        by_trait = [own for fit in fits for own in fit._by_trait]
        weighed = list(dict.fromkeys(by_trait))
        tables = list(dict.fromkeys(own.tables for own in weighed))
        traits, ends = np.cumsum([0, *(len(fit.laws) for fit in fits)]), np.cumsum([0, *(fit.model_count for fit in fits)]).tolist()
        widest = max(fit.relatives.shape[1] for fit in fits)
        relatives, passed = np.full((ends[-1], widest), -1, dtype=np.int64), np.zeros((ends[-1], widest))
        for fit, first, last in zip(fits, ends, ends[1:]):
            places = fit.relatives.shape[1]
            relatives[first:last, :places], passed[first:last, :places] = np.where(fit.relatives >= 0, fit.relatives + first, -1), fit.passed
        return cls(
            weighed, tables, np.array([weighed.index(own) for own in by_trait], dtype=np.int64), np.array([tables.index(own.tables) for own in weighed], dtype=np.int64),
            np.array([own.lanes for own in weighed], dtype=np.int64), np.concatenate([fit._owner + before for fit, before in zip(fits, traits)]),
            laid([law for fit in fits for law in fit.laws.values()], fits[0]._numbers), np.concatenate([fit.sizes for fit in fits]), np.concatenate([fit._noise for fit in fits]),
            [slice(first, last) for first, last in zip(ends, ends[1:])], relatives, passed, np.concatenate([fit.partner for fit in fits]),
        )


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


def _drawn(
    fits: Sequence[PieceChains], common: _Common, number: int, here: slice, genotypes: _Genotypes, ready: _Ready, products: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The passes of every chain of the ``fits`` over a piece, with their ``products`` [records, chains]: its members' effects and how far each went [chains, members], and the sums over the
    passes that count (``draw``). The products change where chains are related."""
    width, first = here.stop - here.start, fits[0]
    tables, loads = np.empty((len(common.tables), width, width), dtype=np.int16), np.zeros((len(common.weighed), width, int(common.lanes.max())), dtype=np.float32)
    for source, into in zip(common.tables, tables):
        source.lay(number, into)
    for own, among, load in zip(common.weighed, common.among.tolist(), loads):
        own.at(number, here, genotypes, tables[among])
        load[:, : own.lanes] = own.load[here]
    linked, partners = zip(*(own.links[number] for own in common.weighed))
    members = first._pieces.members[here]
    for fit in fits:
        for trait, told in fit._told.items():
            if not told[here].all():
                fit._tell(trait, here, genotypes)
    terms = {place: fit._own[trait][:, members] for place, (fit, trait) in enumerate((fit, trait) for fit in fits for trait in fit.laws) if trait in fit._own}
    (signs, laws_here, effect, keys), squares = ready, np.stack([values[members] for fit in fits for values in fit._squares])[common.owner]
    steps, found = effect.astype(np.float64), np.empty((len(effect), len(SUMS) + first._numbers, members.size))
    sides, left, ends = np.concatenate([fit._sides for fit in fits]), np.stack([own.left[here] for own in common.weighed]), np.cumsum([0, *map(len, linked)])
    for tasks, likelihoods in shared_by_chains(terms, squares, laws_here, common.owner, common.sizes, products, genotypes.record, signs, effect, common.relatives):
        with in_turns(len(tasks)):
            launch(
                draw, tasks, products, genotypes.record, signs, tables, common.among, loads, common.lanes, left, np.concatenate(linked), ends, np.stack(partners), laws_here, likelihoods, common.owner,
                common.covered, common.sizes, squares, common.noise, first._before, first._passes, keys, sides, common.passed, common.partner, effect, steps, found,
            )
        del likelihoods
    return effect, steps, found


def _taken(fits: Sequence[PieceChains], of: Sequence[slice], number: int, members: np.ndarray, effect: np.ndarray, found: np.ndarray) -> None:
    """Each of the ``fits`` takes what ``_drawn`` gave for its chains."""
    for fit, its in zip(fits, of):
        fit._take(number, members, effect[its], found[its])


class _OneSet:
    """The chains of ``fits``, one or several, as one set for a read that all of them have begun. What a step changes for all people is in one array, of which each fit has its columns: so one
    product serves a piece for all of them, and no processor waits while another fit's few chains are drawn. Each chain has the same bits whatever stands beside it.

    A helper has the processor that the loops leave free (``one_processor_free``): while the residuals move for one piece it gets the next one ``_Ready``, and then the fits take what the first has found."""

    def __init__(self, fits: Sequence[PieceChains]) -> None:
        self._fits, self._commons = list(fits), dict[tuple[int, ...], _Common]()
        ends = np.cumsum([0, *(fit.model_count for fit in fits)]).tolist()
        self._chains, weighed = [np.arange(*own) for own in zip(ends, ends[1:])], list(dict.fromkeys(own for fit in fits for own in fit._by_trait))
        self._which = np.concatenate([np.array([weighed.index(own) for own in fit._by_trait], dtype=np.int64)[fit._owner] for fit in fits])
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
        self._ready: Future[_Ready] | None = None
        self._helper = ThreadPoolExecutor(1, thread_name_prefix="next-piece")
        self.taking: Future[Any] = begin(self._helper, int)
        """The last piece that moved, on its way to its fits. At first it is nothing, so that the helper is there before a piece moves: a machine may have no room for one more thread."""

    def through(self, start: int, tile: Any) -> Iterator[int]:
        """The next block, whose first column is ``start``, piece by piece: the number of each, moved or not, when it is done."""
        for number, *_same in zip(*(fit._of_block() for fit in self._fits), strict=True):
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
        effect, steps, found = _drawn(fits, common, number, here, genotypes, _Ready.of(fits, common, number) if ready is None else ready.result(), products)
        if then is not None:
            self._ready = begin(self._helper, _Ready.of, fits, common, then)
        members = fits[0]._pieces.members[here]
        signs, along = fits[0]._sign[members], np.zeros((directions, chains.size), dtype=np.float32)
        of_records = np.zeros((genotypes.codes.place.size, chains.size))
        _by_record(genotypes.record, signs, steps, of_records)
        for place, own in enumerate(common.weighed):
            own.along(here, signs, steps, np.flatnonzero(common.covered[common.owner] == place), along)
        # What can fail comes before the fits take their effects: a read that breaks off has moved a piece or it hasn't.
        after = fits[0]._at_hand(then, genotypes.codes, start, tile)
        self.taking.result()
        brought = handed_over(genotypes.codes, of_records, after, self._carried, chains, self._people, self._which, along)
        self.taking, self._products = begin(self._helper, _taken, fits, common.of, number, members, effect, found), None if after is None else brought


class PieceChains:
    """Chains of the traits' ``models`` over ``source``'s genotypes in ``pieces``. ``group``, ``sign``: each member's column and its sign there. A read of them is ``one_read``: ``begin``, the pieces of
    each block (``_OneSet``), and ``end``, the residuals.

    ``names`` [chains, 2]: each one's trait and its number among the trait's chains. With the ``seed`` they alone decide its random numbers, so a trait's chains are the same to
    the bit whatever stands beside them. ``sets``: the set of sums that each adds to. At a visit a chain goes ``before`` times through a piece's members and then ``passes`` times
    more, which count. ``laws`` [trait]: at first the ``Model``'s, with an entry for the slope in each of ``numbers`` once a law has rates; they may be others at every read.

    All chains that read from one ``source`` have the tables together where their people have the same weights, whichever fit they belong to; with the same covariates also what these explain of each
    record and the partners beside them (``_Weighed``). Those that ask for the same read also go through its pieces as one set where they can.

    ``layouts``: in how many ways the members are cut into pieces. Reads of everything take turns between them. Linked records mix well only inside one piece, so where they lie on two sides of a border
    it takes a read whose borders are elsewhere. Each further way takes half as much again for the tables.

    ``paired``: chains 2m and 2m + 1, which have an even number and the next one, take the random numbers of the first, the second one with the normal numbers' signs turned. Each has its exact law, but
    what one has too much the other tends to have too little, so an average over both is nearer to the truth than one over two free chains. They aren't independent: whatever tells an average's error
    from how far chains differ has to take a pair as one, and so both add to one set. Not for yes/no traits, where most effects follow from one uniform number: both chains would go the same way."""

    def __init__(
        self, source: Any, pieces: Pieces, group: np.ndarray, sign: np.ndarray, models: Mapping[int, Model], *, names: np.ndarray, sets: Sequence[int], passes: int, seed: int, before: int = 0,
        numbers: int = 0, layouts: int = 1, paired: bool = False,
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
            broker.reserve(HOST, chains_bytes(self.model_count, members, people, nodes, numbers), "the chains of effects").release_with(self)
        self._numbered, self._sides = self._names, np.ones(self.model_count, dtype=np.float32)  # whose random numbers each takes, and the sign of its normal ones
        if paired:
            first = self._names[::2]
            if np.any(first[:, 1] % 2) or not np.array_equal(self._names[1::2], first + [0, 1]) or not np.array_equal(self._sets[::2], self._sets[1::2]):
                raise ValueError("a pair is two chains of one trait beside each other, with an even number and the next one, that add to one set")
            if any(model.reference is not None for model in self.models):
                raise ValueError("a yes/no trait's chains come without pairs")
            self._numbered, self._sides[1::2] = np.repeat(first, 2, axis=0), -1.0
        self._source, self._pieces, self._group, self._sign = source, pieces, np.asarray(group, dtype=np.int64), np.asarray(sign, dtype=np.float64)
        self._covariates = np.ascontiguousarray(self.models[0].adjusted.values, dtype=np.float64)
        self._residuals, self.effect = np.empty((self.model_count, people)), np.zeros((self.model_count, members), dtype=np.float32)
        for residual, effect, model in zip(self._residuals, self.effect, (self.models[own] for own in self._owner)):
            residual[:] = model.residual
            if model.effect is not None:
                effect[:] = model.effect
        self.relatives, self.passed, self.partner = np.arange(self.model_count)[:, None], np.ones((self.model_count, 1)), np.full(self.model_count, -1)  # nobody but itself (``relate``)
        self.sizes = np.zeros(self.model_count)
        self._each = np.bincount(self._sets)  # how many chains a set has
        self._gather: Gather | None = None
        self._before, self._passes, self._numbers, self._seed, self.reads = before, passes, numbers, seed, 0
        # Within a read: the residuals as its pieces leave them, the pieces that had moved where it began in the middle, those that have by now, and what may save the fit after a block.
        self._under_way: np.ndarray | None = None
        self._before_it, self._moved = 0, 0
        self._midway: tuple[np.ndarray, np.ndarray] | None = None
        self.saves: Callable[[], None] | None = None
        moved = [pieces.moved(PIECE * turn // layouts) for turn in range(1, layouts)]
        # Where no block is longer than a piece they are all the same, and the pieces stay as they are.
        self._layouts = [_Layout(own, [None] * len(models)) for own in (pieces, *(own for own in moved if own.key != pieces.key))]
        self._by_trait = self._layouts[0].by_trait
        self._about = {trait: model.reference for trait, model in zip(self.laws, self.models) if model.reference is not None}
        self._told = {trait: np.zeros(members, dtype=bool) for trait in self._about}  # the members whose records have said what they have to about it, in the pieces' order
        self._asked = dict[int, Asked]()  # while there are others
        if broker is not None and self._about:
            of_member = np.dtype(np.float32).itemsize * len(OWN_TERMS) + np.dtype(np.float64).itemsize + np.dtype(bool).itemsize
            broker.reserve(HOST, len(self._about) * members * of_member, "the likelihoods that a yes/no trait's records have by themselves").release_with(self)
        self._own = {trait: np.zeros((len(OWN_TERMS), members), dtype=np.float32) for trait in self._about}
        self._squares = [np.zeros(members) if model.squares is None else model.squares for model in self.models]

    def _chains_of(self, trait: int) -> tuple[int, np.ndarray]:
        """The place of a ``trait``, and which chains are its."""
        place = list(self.laws).index(trait)
        return place, np.flatnonzero(self._owner == place)

    def predictors(self, trait: int) -> np.ndarray:
        """The log odds of everybody in each chain of a yes/no ``trait`` as it stands [chains, n], with the covariates' best part."""
        return self._about[trait].predictors(self._residuals[self._chains_of(trait)[1]])

    def write_about(self, trait: int, reference: Reference) -> None:
        """From now on the likelihood of a yes/no ``trait`` is written about ``reference``. Its chains keep their effects, and so their log odds but for the covariates' part. What its records say there
        comes with the next read that moves them. Sums from before belong to another likelihood (``restart``)."""
        place, chains = self._chains_of(trait)
        covariates = self._covariates[:, self.models[place].adjusted.columns]
        reference = reference.in_steps(covariates)
        self._residuals[chains] = reference.residuals(covariates, self.predictors(trait))
        self.models[place] = self.models[place]._replace(root=np.sqrt(reference.weights), factor=reference.factor)
        self._about[trait], self._told[trait][:] = reference, False
        self._asked.pop(trait, None)

    def relate(self, relatives: np.ndarray, passed: np.ndarray, partner: np.ndarray, residuals: np.ndarray) -> None:
        """From now on measured chains are related: a step of chain c moves the residual of chain ``relatives`` [c, p] ``passed`` [c, p] times as far as its own. ``relatives`` [chains, places] has the same row for all that
        belong together, in the order in which they are drawn, and -1 behind them; to itself a chain passes its steps on once. ``partner`` [chains]: the place of the one with which it may exchange effects, or -1; of two that
        exchange, one names the other. ``residuals`` [chains, n] are those that go with it (``residuals``).

        That is what traits of the same people need whose effects are sums over sources, B = C W', with chance errors of covariance S between them: given all other sources, the source with column w has the likelihood of one
        measured trait with noise 1 / q, q = w'S^-1 w, and the residuals R S^-1 w / q, R those of the traits. A step of the source f moves them w_f'S^-1 w / q times as far as its own."""
        relatives, passed = np.asarray(relatives, dtype=np.int64), np.asarray(passed, dtype=np.float64)
        those, partner = relatives >= 0, np.asarray(partner, dtype=np.int64)
        place = np.argmax(relatives == np.arange(self.model_count)[:, None], axis=1)
        if relatives.shape != passed.shape or len(relatives) != self.model_count or np.any(relatives[np.arange(self.model_count), place] != np.arange(self.model_count)):
            raise ValueError("every chain is one of its own relatives")
        if np.any(those[:, 1:] > those[:, :-1]) or not np.array_equal(relatives[relatives[:, 0]], relatives) or np.any(passed[np.arange(self.model_count), place] != 1.0):
            raise ValueError("chains that are related have the same relatives in the same order, and each takes its own steps once")
        if partner.shape != place.shape or np.any(partner >= those.sum(axis=1)) or np.any(partner == place):
            raise ValueError("a chain exchanges effects with another one of its relatives")
        roots, columns = [self.models[own].root for own in self._owner], [self.models[own].adjusted.columns for own in self._owner]
        for chain in np.flatnonzero(those.sum(axis=1) > 1):
            if self.models[self._owner[chain]].reference is not None or not np.array_equal(roots[chain], roots[relatives[chain, 0]]) or not np.array_equal(columns[chain], columns[relatives[chain, 0]]):
                raise ValueError("only measured traits of the same people with the same covariates are drawn together")
        self.relatives, self.passed, self.partner, self._residuals[:] = relatives, passed, partner, residuals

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

    def resize(self, factors: np.ndarray, targets: np.ndarray) -> None:
        """Every chain's effects times its factor c, and the variances they are drawn from times c^2. ``targets`` [traits, n], the traits in rising order: W^1/2 (z - C g),
        what the residuals are without any effect. They follow without a read, for their distance from the target goes as the effects do."""
        if self.relatives.shape[1] > 1:
            raise ValueError("the size of one of several related chains also changes the residuals of the others")
        factors = np.asarray(factors, dtype=np.float64)
        self.sizes += 2.0 * np.log(factors)
        for effect, residual, factor, trait in zip(self.effect, self._residuals, factors, self._owner, strict=True):
            effect[:] = effect * factor
            residual *= factor
            residual += (1.0 - factor) * targets[trait]

    def measured(self, targets: np.ndarray) -> np.ndarray:
        """r'r and r'target of each chain [2, chains], ``targets`` as for ``resize``: with the target's own square they give the noise, and what a factor of the effects changes."""
        chains = [(residual, targets[trait]) for residual, trait in zip(self._residuals, self._owner)]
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
        found = {name: getattr(self, name) for name in _HELD if name in vars(self)} | {"sides": self._sides}
        if self._under_way is not None:
            found["midway"] = np.array(self._next), self._under_way
        if self._about:
            found["about"] = {trait: tuple(reference) for trait, reference in self._about.items()}
        return {"residuals": self.residuals(), "reads": np.array(self.reads), **found}

    def go_on(
        self, residuals: np.ndarray, reads: int, about: Mapping[int, tuple[np.ndarray, ...]] | None = None, midway: tuple[np.ndarray, np.ndarray] | None = None,
        sides: np.ndarray | None = None, **held: np.ndarray,
    ) -> None:
        """From what others ``held``. ``midway``: they were within a read. The next one, asked for as that one was, begins after the pieces that it had moved."""
        if sides is not None and not np.array_equal(sides, self._sides):
            raise ValueError("chains in pairs can't go on from single ones, nor the other way round: they would have other random numbers")
        self._midway = midway
        for trait, reference in (about or {}).items():
            self.write_about(trait, Reference(*reference))
        self._residuals[:], self.reads = residuals, int(reads)
        self.restart()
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
                found = _Weighed(_tables(self._source, self._pieces, shares_of(now)), now, adjusted, self.effect.shape[1])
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
            self._midway, self._under_way = (np.array(self._moved), self._under_way), None
        if np.any(np.asarray(noise)[np.isin(self._names[:, 0], list(self._about))] != 1.0):
            raise ValueError("a yes/no trait's noise is in its weights")
        self._streams = np.array([np.random.SeedSequence([self._seed, trait, chain, self.reads]).generate_state(1, np.uint64)[0] for trait, chain in self._numbered.tolist()], dtype=np.uint64)
        self._pieces, self._by_trait = self._layouts[self.reads % len(self._layouts) if pieces is None else 0]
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
        for place, own in enumerate(self._by_trait):
            own.clear(self._residuals, np.flatnonzero(self._owner == place))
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
            self._asked[trait] = Asked.about(self._about[trait], self._covariates[:, self.models[place].adjusted.columns])
        found = terms_of(genotypes.codes, self._asked[trait]).of(genotypes.record, self._sign[members])
        self._squares[place][members] = found.square
        for into, name in zip(self._own[trait], OWN_TERMS, strict=True):
            into[members] = getattr(found, name)
        self._told[trait][here] = True
        if self._told[trait].all():
            del self._asked[trait]

    def _take(self, number: int, members: np.ndarray, effect: np.ndarray, found: np.ndarray) -> None:
        """The ``effect`` [chains, members] that the draws of a piece left, and their sums, ``found`` [chains, ``SUMS`` and then the law's numbers, members]."""
        self.effect[:, members], self._moved = effect, number + 1
        if self._gather is None:
            _add_up(found, self._sets, members, self.sums)
            self.visits[members] += self._passes
        else:
            of_sets = np.zeros((self._each.size, *found.shape[1:]))
            for one, into in zip(found, self._sets):
                of_sets[into] += one
            self._gather(number, members, of_sets)
