"""Samples from the posterior of the effects, by Gibbs sweeps over the pieces of ``piece_sweeps``.

A chain is a model of a ``Part``: it has its trait's law and its own noise, weights and overall size of the effects. At a piece one product with its genotypes
gives every chain its records' x_j'r. Then each chain goes through the piece's members several times and draws each effect from its law given all others, its node summed
over; the steps come off by the piece's table of correlations, less what the covariates explain of them (``_loads``): two records that follow the same ancestry aren't linked
beside it. In a table every person counts by their weight in the trait it belongs to, as they do in the residuals: by other links a chain's steps would not come off, and it can grow without end. So where a
yes/no trait's likelihood is written anew and its people count otherwise, the next read makes its table again. Traits in which all people count alike have one together. One product moves all residuals. So the residual is that of the effects as they
are held, and what the table rounds away is gone at the piece's next product. These products are most of a read, and in single precision: what that rounds in x_j'r is far below the spread that the
people's noise gives it.

A record's effect on a yes/no trait is drawn from the likelihood that it has by itself (``yes_no_terms``), at a noise of 1. What it is written about moves with the chains (``write_about``)."""
from __future__ import annotations

import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import fields, replace
from functools import cached_property
from itertools import zip_longest
from typing import Any, NamedTuple

import numba
import numpy as np

from sv_pgs.covariates import Adjusted
from sv_pgs.dual_solve import BlockWork, looking
from sv_pgs.host_kernels import launch
from sv_pgs.fit_journal import midway
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.piece_sweeps import _BY_MODEL, _MEAN, _QUANTITIES, _UNIT, PIECE, Part, Pieces, PieceSweeps, _Genotypes, _Tables, shares_of
from sv_pgs.progress import timing
from sv_pgs.shared_crosses import all_or_nothing
from sv_pgs.shared_rows import SharedRows
from sv_pgs.visits import KINDS, LANES, OWN_TERMS, SUMS, WORD, Law, Laws, Likelihoods, all_measured, draw, laid, links
from sv_pgs.yes_no_terms import Asked, Reference, terms_of


LAYOUTS = 2
"""The chains that sample take turns between so many ways to cut the records into pieces (``PieceChains``), as those on a card do (``card_sampler.two_layouts``)."""


def _beside(table: np.ndarray, load: np.ndarray, left: np.ndarray) -> np.ndarray:
    """A piece's ``table`` without what the covariates explain of each correlation, by the members' ``load`` and what is ``left`` of them (``_loads``), rounded as a card
    keeps it. A member of which nothing is left is linked to nobody."""
    load, per_left = load.astype(np.float64), np.where(left > _UNIT, 1.0 / np.sqrt(left), 0.0)
    found = (table * _UNIT - load @ load.T) * per_left[:, None] * per_left
    return np.rint(np.clip(found, -1.0, 1.0) / _UNIT).astype(np.int16)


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


def chains_of(part: Part, count: int) -> Part:
    """``count`` chains of each of ``part``'s models, one model's after the other's. What has an entry for each model is shared, for chains only read it."""
    models = np.repeat(np.arange(len(part.pieces)), count)
    return Part(**{
        own.name: tuple(getattr(part, own.name)[model] for model in models) if own.name in _BY_MODEL else getattr(part, own.name)[models] for own in fields(Part)
    })


_IN_COMMON = ("its row", "its sign", "its log scale", "its square", "its log scale in the fit's own order", "how often it was visited")
"""What a trait's chains have once for all of them of each record, beside its class and the laws ``held`` of their ``Part``."""


def common_bytes(members: int) -> int:
    """The host's bytes of what a trait's chains have in common (``chains_of``), beside the law that they are told of later."""
    return members * (np.dtype(np.float64).itemsize * (_QUANTITIES + len(_IN_COMMON)) + np.dtype(np.uint8).itemsize)


def chains_bytes(chains: int, members: int, samples: int, nodes: int, numbers: int = 0) -> int:
    """The host's bytes of ``chains`` of one trait with what they have in common, beside the laws they are told of and the sums of their sets. Each holds its effects, of every person its weight, image and carried residual in single
    and its mask and residual in double precision, for the moment in which a read begins the weighted residual twice more (while the chains are made it is less), and what it finds at a piece, also for ``numbers`` of the
    law. The piece's terms under each node, and what was seen of the nodes, are there once for each processor.

    Fits begin a read one after the other, and only then are they laid side by side (``_OneSet``), one array by person at a time: that has its room where the weighted residuals were."""
    single, double, piece = np.dtype(np.float32).itemsize, np.dtype(np.float64).itemsize, min(PIECE, members)
    of_people = single * len(("weight", "image", "carried")) + double * len(("mask", "residual", "weighted", "weighted by person"))
    at_piece = double * (len(SUMS) + numbers + len(("square", "step", "effect")))
    on_processor = single * (KINDS + 2) * (nodes + LANES)
    return common_bytes(members) + chains * (single * members + of_people * samples + at_piece * piece) + min(chains, numba.get_num_threads()) * on_processor * piece


def averaging_bytes(sets: int, members: int) -> int:
    """The host's bytes of the sums of ``sets`` of chains, in whose place their averages come at the end (``last_averages``), and of the visits that one set's are divided by."""
    return np.dtype(np.float64).itemsize * (sets * len(SUMS) + 1) * members


def explained_bytes(members: int, covariates: int) -> int:
    """The host's bytes of what one set of ``covariates`` explains of each member (``_loads``), the loads filled up to whole lanes, and of who may trade places beside it (``links``)."""
    row = np.dtype(np.int64).itemsize + np.dtype(np.uint64).itemsize * -(-min(PIECE, members) // WORD)
    return members * (np.dtype(np.float32).itemsize * -(-covariates // LANES) * LANES + np.dtype(np.float64).itemsize + row)


_HELD = ("effect", "sums", "sizes", "visits")


Gather = Callable[[int, np.ndarray, np.ndarray], None]


def one_read(_source: Any, wanted: list[tuple[PieceChains, np.ndarray, Sequence[int] | None, Gather | None]]) -> BlockWork:
    """A read for each of ``wanted``, with what its ``PieceChains.begin`` takes, all in one read of the genotypes."""
    for chains, noise, pieces, gather in wanted:
        chains.begin(noise, pieces, gather)
    sets = [own[0].by_itself() if len(own) == 1 else _OneSet(own) for own in _alike([chains for chains, *_rest in wanted])]

    def block(start: int, _stop: int, tile: Any, _shared: dict, _rows: dict) -> None:
        # All sets are at a piece before the next one comes, so what is kept of a piece is needed in one go.
        for _numbers in zip_longest(*(own.through(start, tile) for own in sets)):
            pass
        for chains, *_rest in wanted:
            chains.passed()

    return BlockWork(block=block, answers=lambda: [chains.end() for chains, *_rest in wanted], in_order=True, looks_at=looking([chains.looks_at for chains, *_rest in wanted]))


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
        self.links: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def at(self, number: int, here: slice, genotypes: _Genotypes, table: np.ndarray) -> None:
        """The loads and partners of the members of the piece ``number``, whose correlations are the ``table``, are there afterwards."""
        if number not in self.links:
            load, self.left[here] = _loads(genotypes, self._directions, self.weights)
            self.load[here, : load.shape[1]], self.links[number] = load, links([_beside(table, load, self.left[here])])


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


def _drawn(
    fits: Sequence[PieceChains], common: _Common, number: int, here: slice, genotypes: _Genotypes, products: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The passes of every chain of the ``fits`` over a piece, with their ``products`` [records, chains]: its members' effects and how far each went [chains, members], and the sums over the
    passes that count (``draw``)."""
    width, first = here.stop - here.start, fits[0]
    tables, loads = np.empty((len(common.tables), width, width), dtype=np.int16), np.zeros((len(common.weighed), width, int(common.lanes.max())), dtype=np.float32)
    for source, into in zip(common.tables, tables):
        source.of(number, genotypes.codes, genotypes.record)
        into[:] = source.table(number)
    for own, among, load in zip(common.weighed, common.among.tolist(), loads):
        own.at(number, here, genotypes, tables[among])
        load[:, : own.lanes] = own.load[here]
    linked, _ends, partners = zip(*(own.links[number] for own in common.weighed))
    laws, members = [law for fit in fits for law in fit.laws.values()], first._pieces.members[here]
    likelihoods, which, terms = all_measured(len(laws), members.size), list[int](), list[np.ndarray]()
    for fit in fits:
        for trait, told in fit._told.items():
            if not told[here].all():
                fit._tell(trait, here, genotypes)
        for trait in fit.laws:
            which.append(len(terms) if trait in fit._own else -1)
            if trait in fit._own:
                terms.append(fit._own[trait][:, here])
    if terms:
        likelihoods = Likelihoods(np.array(which, dtype=np.int64), np.stack(terms))
    laws_here = Laws(
        *common.laid, np.stack([fit._models.classes[one][here] for fit in fits for one in fit._first]), np.stack([law.log_scale[members] for law in laws]),
        np.stack([np.ones(members.size) if law.acting is None else law.acting[members] for law in laws]),
    )
    effect, squares = np.concatenate([fit.effect.take(members, axis=1) for fit in fits]), np.stack([values[here] for fit in fits for values in fit._models.squares])
    steps, found = effect.astype(np.float64), np.empty((len(effect), len(SUMS) + first._numbers, members.size))
    keys = np.array(
        [np.random.SeedSequence([fit._seed, trait, chain, fit.reads, number]).generate_state(1)[0] for fit in fits for trait, chain in fit._names.tolist()], dtype=np.int64,
    )
    launch(
        draw, products, genotypes.record, first._signs[here], tables, common.among, loads, common.lanes, np.stack([own.left[here] for own in common.weighed]), np.concatenate(linked),
        np.cumsum([0, *map(len, linked)]), np.concatenate(partners), laws_here, likelihoods, common.owner, common.covered, common.sizes, squares, common.noise, first._before, first._passes,
        keys, effect, steps, found,
    )
    return effect, steps, found


def _go_through(
    sweeps: PieceSweeps, chains: np.ndarray, fits: Sequence[PieceChains], common: _Common, number: int, here: slice, genotypes: _Genotypes, products: np.ndarray,
) -> None:
    """The ``fits``, whose ``chains`` these are among those of ``sweeps``, move a piece. What can fail comes before they take its effects: a read that breaks off has moved a piece or it hasn't."""
    effect, steps, found = _drawn(fits, common, number, here, genotypes, products)
    sweeps._move_by(genotypes, here, chains, steps)
    for fit, its in zip(fits, common.of):
        fit._take(number, fit._pieces.members[here], effect[its], found[its])


class _OneSet(PieceSweeps):
    """The chains of several ``fits`` as one set for a read that all of them have begun. What a step changes for all people is in one array, of which each fit has its columns: so one product
    serves a piece for all of them, and no processor waits while another fit's few chains are drawn. Each chain has the bits that it has alone."""

    def __init__(self, fits: Sequence[PieceChains]) -> None:
        self._fits, self._commons = list(fits), dict[tuple[int, ...], _Common]()
        self._signs, self._covariates = fits[0]._signs, fits[0]._covariates
        self._counts, width = np.concatenate([fit._counts for fit in fits]), max(fit._owns.shape[1] for fit in fits)
        more = [width - fit._owns.shape[1] for fit in fits]
        self._owns = np.concatenate([np.pad(fit._owns, ((0, 0), (0, own)), constant_values=-1) for fit, own in zip(fits, more)])
        self._factors = np.concatenate([np.pad(fit._factors, ((0, 0), (0, own), (0, own))) for fit, own in zip(fits, more)])
        for name in ("_carried", "_weights", "_image", "_sums"):
            whole, first = np.ascontiguousarray(np.concatenate([getattr(fit, name) for fit in fits], axis=-1)), 0
            setattr(self, name, whole)
            for fit in fits:
                setattr(fit, name, whole[..., first : first + fit.model_count])
                first += fit.model_count

    @property
    def model_count(self) -> int:
        return self._counts.size

    def through(self, start: int, tile: Any) -> Iterator[int]:
        for number, *_same in zip(*(fit._of_block() for fit in self._fits), strict=True):
            movers = tuple(at for at, fit in enumerate(self._fits) if number in fit._moving)
            if movers:
                self._sweep_those(movers, number, *self._fits[movers[0]]._there(number, start, tile))
            yield number

    def _sweep_those(self, movers: tuple[int, ...], number: int, here: slice, genotypes: _Genotypes) -> None:
        """A piece that only the fits ``movers`` move in this read, or all."""
        fits = [self._fits[at] for at in movers]
        if movers not in self._commons:
            self._commons[movers] = _Common.each_other(fits)
        ends = np.cumsum([0, *(fit.model_count for fit in self._fits)])
        chains = np.concatenate([np.arange(ends[at], ends[at + 1]) for at in movers])
        carried = self._carried if chains.size == self.model_count else np.ascontiguousarray(self._carried[:, chains])
        products = genotypes.codes.back(carried, self._sums[chains], np.float32)
        _go_through(self, chains, fits, self._commons[movers], number, here, genotypes, products)


class PieceChains(PieceSweeps):
    """The models of ``parts`` as chains, each from the means its ``Part`` holds: ``begin``, ``step`` and ``end`` as for sweeps, at ``end`` the residuals alone.

    ``names`` [chains, 2]: each one's trait and its number among the trait's chains. With the ``seed`` they alone decide its random numbers, so a trait's chains are the same to
    the bit whatever stands beside them. ``adjusted``: each trait's covariates, the traits in rising order. All that is told of members is in the fit's own order, whichever pieces they are in. ``sets``: the set of sums that each adds to. At a visit a chain goes ``before`` times through a piece's members and then ``passes`` times
    more, which count. ``laws`` [trait]: at first the ``Part``'s, with an entry for the slope in each of ``numbers`` once a law has rates; they may be others at every read.

    ``yes_no`` [trait]: what the likelihood of each yes/no trait is written about at first. Its ``Part`` has the weights, factors and residuals of this ``Reference``. Its squares come from the reads.

    All chains that read from one ``source`` have the tables together where their people have the same weights, whichever fit they belong to; with the same covariates also what these explain of each
    record and the partners beside them (``_Weighed``). Those that ask for the same read also go through its pieces as one set where they can (``_OneSet``).

    ``layouts``: in how many ways the members are cut into pieces. Reads of everything take turns between them. Linked records mix well only inside one piece, so where they lie on two sides of a border
    it takes a read whose borders are elsewhere. Each further way has tables of its own."""

    _KEPT_IN = np.float32

    def __init__(
        self, source: Any, group: np.ndarray, sign: np.ndarray, adjusted: Sequence[Adjusted], parts: Sequence[Part], *, names: np.ndarray, sets: Sequence[int], passes: int, seed: int,
        before: int = 0, numbers: int = 0, yes_no: Mapping[int, Reference] | None = None, layouts: int = 1,
    ) -> None:
        members, nodes, broker = parts[0].pieces[0].members.size, max(part.grid.shape[-1] for part in parts), current_broker()
        if broker is not None:
            broker.reserve(HOST, chains_bytes(len(names), members, parts[0].masks.shape[1], nodes, numbers), "the chains of effects").release_with(self)
        super().__init__(source, group, sign, adjusted[0].values, parts)
        self._names, self._sets = np.asarray(names, dtype=np.int64), np.asarray(sets, dtype=np.int64)
        if self._names.shape != (self.model_count, 2) or self._sets.shape != (self.model_count,) or np.unique(self._names, axis=0).shape[0] != self.model_count:
            raise ValueError(f"{self.model_count} chains need a name of their own and a set of sums each")
        state, (traits, self._first, self._owner) = self._models, np.unique(self._names[:, 0], return_index=True, return_inverse=True)
        if len(adjusted) != traits.size:
            raise ValueError(f"{traits.size} traits need their covariates each, not {len(adjusted)}")
        place = np.argsort(self._pieces.members)  # of each member among the pieces', the order of a ``Part``
        self.laws = {
            int(trait): Law(state.log_density[one, :, : state.node_counts[one]], state.grid[one, :, : state.node_counts[one]], state.log_scale[one][place])
            for trait, one in zip(traits, self._first)
        }
        self.effect = np.empty((self.model_count, members), dtype=np.float32)
        for own, into in zip(state.held, self.effect, strict=True):
            into[:] = own[_MEAN, place]
        self.sizes = np.zeros(self.model_count)
        self.visits = np.zeros(members, dtype=np.int64)
        """How often each chain has added a member's laws to the sums of its set."""
        self._each = np.bincount(self._sets)  # how many chains a set has
        self._gather: Gather | None = None
        self._before, self._passes, self._numbers, self._seed, self.reads = before, passes, numbers, seed, 0
        # Within a read: whether one goes on, the pieces that had moved where it began in the middle, those that have by now, and what may save the fit after a block.
        self._reads_now, self._before_it, self._moved = False, 0, 0
        self._midway: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.saves: Callable[[], None] | None = None
        self._adjusted, self._common = list(adjusted), None
        cuts = [self._pieces, *(self._pieces.moved(PIECE * turn // layouts) for turn in range(1, layouts))]
        # Where no block is longer than a piece they are all the same.
        self._layouts = [_Layout(pieces, [None] * traits.size) for pieces in {own.key: own for own in cuts}.values()]
        self._by_trait = self._layouts[0].by_trait
        self._about = dict(yes_no or {})
        self._told = {trait: np.zeros(members, dtype=bool) for trait in self._about}  # the members that have said what they have to about it, in the pieces' order
        self._asked = dict[int, Asked]()  # while there are others
        if broker is not None and self._about:
            of_member = np.dtype(np.float32).itemsize * len(OWN_TERMS) + np.dtype(np.float64).itemsize + np.dtype(bool).itemsize
            broker.reserve(HOST, len(self._about) * members * of_member, "the likelihoods that a yes/no trait's records have by themselves").release_with(self)
        self._own = {trait: np.zeros((len(OWN_TERMS), members), dtype=np.float32) for trait in self._about}
        squares = {trait: np.zeros(members) for trait in self._about}
        self._models = replace(state, squares=tuple(squares.get(trait, given) for trait, given in zip(self._names[:, 0].tolist(), state.squares, strict=True)))

    def predictors(self, trait: int) -> np.ndarray:
        """The log odds of everybody in each chain of a yes/no ``trait`` as it stands [chains, n], with the covariates' best part."""
        return self._about[trait].predictors(self._models.residuals[self._names[:, 0] == trait])

    def write_about(self, trait: int, reference: Reference) -> None:
        """From now on the likelihood of a yes/no ``trait`` is written about ``reference``. Its chains keep their effects, and so their log odds but for the covariates' part. What its records say there
        comes with the next read that moves them. Sums from before belong to another likelihood (``restart``)."""
        chains, state = np.flatnonzero(self._names[:, 0] == trait), self._models
        covariates = self._covariates[:, state.columns[chains[0]]]
        state.residuals[chains] = reference.residuals(covariates, self.predictors(trait))
        state.masks[chains], self._weights[:, chains] = np.sqrt(reference.weights), reference.weights[:, None]
        self._factors[chains, : covariates.shape[1], : covariates.shape[1]] = reference.factor
        self._about[trait], self._told[trait][:] = reference, False
        self._asked.pop(trait, None)

    @cached_property
    def sums(self) -> np.ndarray:
        """[sets, ``SUMS`` and then the law's numbers, members]. Made when a read first adds to them: beside few chains they are most of what a trait holds."""
        return np.zeros((self._each.size, len(SUMS) + self._numbers, self.effect.shape[1]))

    def restart(self) -> None:
        """The sums begin again: what came before was the way there."""
        vars(self).pop("sums", None)
        self.visits[:] = 0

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
        factors = np.asarray(factors, dtype=np.float64)
        self.sizes += 2.0 * np.log(factors)
        for effect, residual, factor, trait in zip(self.effect, self._models.residuals, factors, self._owner, strict=True):
            effect[:] = effect * factor
            residual *= factor
            residual += (1.0 - factor) * targets[trait]

    def measured(self, targets: np.ndarray) -> np.ndarray:
        """r'r and r'target of each chain [2, chains], ``targets`` as for ``resize``: with the target's own square they give the noise, and what a factor of the effects changes."""
        chains = [(residual, targets[trait]) for residual, trait in zip(self._models.residuals, self._owner)]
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

    def held(self) -> dict[str, Any]:
        """All that chains of the same names, seed and laws need to ``go_on`` elsewhere to the bit, as it stands until the next read or, within one, until its next block. What the records say about a
        yes/no trait's ``Reference`` they say there again."""
        found = {name: getattr(self, name) for name in _HELD if name in vars(self)}
        if self._reads_now:
            found["midway"] = np.array(self._next), self._carried, self._sums
        if self._about:
            found["about"] = {trait: tuple(reference) for trait, reference in self._about.items()}
        return {"residuals": self.residuals(), "reads": np.array(self.reads), **found}

    def go_on(
        self, residuals: np.ndarray, reads: int, about: Mapping[int, tuple[np.ndarray, ...]] | None = None, midway: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None, **held: np.ndarray,
    ) -> None:
        """From what others ``held``. ``midway``: they were within a read. The next one, asked for as that one was, begins after the pieces that it had moved."""
        self._midway = midway
        for trait, reference in (about or {}).items():
            self.write_about(trait, Reference(*reference))
        self._models.residuals[:], self.reads = residuals, int(reads)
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
        weights = [np.square(mask) for mask in self._models.masks[self._first]]
        self._common = None
        for _pieces, by_trait in self._layouts:
            by_trait[:] = [None if own is None or not np.array_equal(own.weights, now) else own for own, now in zip(by_trait, weights, strict=True)]
        for trait in [trait for trait, own in enumerate(self._by_trait) if own is None]:
            adjusted, there = self._adjusted[trait], [own for own in in_use if np.array_equal(own.weights, weights[trait])]
            # The same covariates are one array for everybody (``shared_covariates``), whoever has the trait.
            found = next((own for own in there if own.everybody is adjusted.everybody), None)
            if found is None:
                shares = shares_of(weights[trait])
                if there:
                    tables = there[0].tables
                elif shares is None:
                    tables = self._tables
                else:
                    tables = _Tables(self._pieces, shares, self._tables if all_or_nothing(shares) else None)
                found = _Weighed(tables, weights[trait], adjusted, self.effect.shape[1])
                in_use.add(found)
            self._by_trait[trait] = found

    def goes_with(self, other: PieceChains) -> bool:
        """Whether both can go through a piece as one set: the same members, passes and numbers of the law, and covariates from one array."""
        own, its = ((chains._pieces.key, chains._before, chains._passes, chains._numbers) for chains in (self, other))
        return own == its and all(
            getattr(self, name) is getattr(other, name) or np.array_equal(getattr(self, name), getattr(other, name)) for name in ("_rows", "_signs", "_covariates")
        )

    def by_itself(self) -> PieceChains:
        """Its own columns of what it had with others in an earlier read (``_OneSet``)."""
        self._weights, self._image = np.ascontiguousarray(self._weights), np.ascontiguousarray(self._image)
        return self

    def begin(self, noise: np.ndarray, pieces: Sequence[int] | None = None, gather: Gather | None = None) -> None:
        """A read begins, each chain at its ``noise``, 1 for a yes/no trait. Only ``pieces`` of the first layout move, or all of the one whose turn it is; the effects of the others stay in the residuals.

        ``gather`` takes what the sums and the visits else would count, after each piece: its number, its members and their part of the sums, over this read alone.

        Where the read before broke off, for want of memory say, this is the same one, asked for again (``side_by_side``): it goes on after the last piece that moved."""
        self._gather = gather
        if self._reads_now and self._midway is None:
            self._midway = np.array(self._moved), self._carried, self._sums
            self._image[:] = 0.0
        if np.any(np.asarray(noise)[np.isin(self._names[:, 0], list(self._about))] != 1.0):
            raise ValueError("a yes/no trait's noise is in its weights")
        self._pieces, self._by_trait = self._layouts[self.reads % len(self._layouts) if pieces is None else 0]
        self._weigh_anew()
        self._open(noise, pieces)
        self._carried = self._carried.astype(np.float32)
        self._common = _Common.each_other([self])
        self._before_it = 0
        if self._midway is not None:
            (moved, self._carried[:], self._sums[:]), self._midway = self._midway, None
            self._before_it = int(moved)
            self._moving = frozenset(piece for piece in self._moving if piece >= moved)
        self._moved, self._reads_now = self._before_it, True

    def passed(self) -> None:
        """A block is done for all chains of the read. The fit may be saved here, but not before a read that began in its middle has come farther."""
        if self.saves is not None and self._next > self._before_it:
            self.saves()

    def end(self) -> np.ndarray:
        """After the last block: the residuals [chains, n]. The log has a line where tables that traits go by had to be made again."""
        self._close()
        again, seconds = map(sum, zip(*(tables.made_again() for tables in self._common.tables)))
        if again:
            timing("tables_again", seconds, pieces=again)
        self.reads += 1
        self._reads_now, self._gather = False, None
        return self.residuals()

    def _genotypes(self, number: int, codes: SharedRows, rows: np.ndarray) -> _Genotypes:
        return self._common.tables[0].of(number, codes, rows)

    def _sweep_piece(self, number: int, here: slice, genotypes: _Genotypes) -> None:
        products = genotypes.codes.back(self._carried, self._sums, np.float32)
        _go_through(self, np.arange(self.model_count), [self], self._common, number, here, genotypes, products)

    def _tell(self, trait: int, here: slice, genotypes: _Genotypes) -> None:
        """What the records of a piece say of a yes/no ``trait`` about its reference."""
        first = int(np.flatnonzero(self._names[:, 0] == trait)[0])
        if trait not in self._asked:
            self._asked[trait] = Asked.about(self._about[trait], self._covariates[:, self._models.columns[first]])
        found = terms_of(genotypes.codes, self._asked[trait]).of(genotypes.record, self._signs[here])
        self._models.squares[first][here] = found.square
        for into, name in zip(self._own[trait], OWN_TERMS, strict=True):
            into[here] = getattr(found, name)
        self._told[trait][here] = True
        if self._told[trait].all():
            del self._asked[trait]

    def _take(self, number: int, members: np.ndarray, effect: np.ndarray, found: np.ndarray) -> None:
        """The ``effect`` [chains, members] that the draws of a piece left, and their sums, ``found`` [chains, ``SUMS`` and then the law's numbers, members]."""
        self.effect[:, members], self._moved = effect, number + 1
        if self._gather is None:
            for one, into in zip(found, self._sets):
                self.sums[into][:, members] += one
            self.visits[members] += self._passes
        else:
            of_sets = np.zeros((self._each.size, *found.shape[1:]))
            for one, into in zip(found, self._sets):
                of_sets[into] += one
            self._gather(number, members, of_sets)
