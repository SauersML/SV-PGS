"""The posterior of many traits' effects by sampling, several chains of each side by side on one card (``cuda/draw.cu``).

A read of the genotypes draws every effect of every chain given all others, as often as wanted inside each piece. The genotypes, the tables of correlations, the effects, the residuals
and the random numbers stay on the card. A column is one chain of one trait: chains share their trait's people, covariates, squares and prior.

On several cards (``card_shares``) each has all records and effects and some of the people. It draws the pieces of its own stretch of the genome, from everybody's products, and all
cards take every step. So the draws are one card's."""
from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, NamedTuple

import numpy as np

from sv_pgs.card_genotypes import PEOPLE_A_BLOCK, CardGenotypes, Covariates, People, far_apart
from sv_pgs.card_log_odds import LogOdds
from sv_pgs.card_shares import CHUNK, Share, Shares, alone, by_chunk
from sv_pgs.card_tables import WORD, Tables, tables_bytes
from sv_pgs.cuda import kernel
from sv_pgs.memory_broker import current_broker, device_pool, to_host
from sv_pgs.packed_genotypes import GROUP, PackedGenotypes
from sv_pgs.piece_sweeps import PIECE
from sv_pgs.shared_codes import HeldRecords
from sv_pgs.visits import SUMS
from sv_pgs.yes_no_terms import BEYOND, CURVE, DEVIATIONS, _points

# A launch's threads: eight warps of 32, a power of two as the kernels' sums over a block need; no result depends on it.
_THREADS = 256
# The threads of a warp, each of which takes one size of the points; no result depends on it.
_LANES = 32
_WARPS = _THREADS // _LANES
"""The columns that ``draw`` takes in one block, a warp each; no result depends on it."""
# The variance of people's scores that pieces drawn at once may add: of four of 976 pieces, calculated and in the test of the closed form; it decides how many
# are drawn at once.
_ADDED = 0.003
"""The most that drawing pieces at once may add to the variance of people's scores, as a share of it."""


def drawn_at_once(members: int, people: int) -> int:
    """How many pieces are drawn at once. What two of them have in common by chance is not foreseen, so each beside the first adds up to one piece's share of all to the variance of
    people's scores. How many the ``people`` of a trait allow is a power of two: so traits that nearly as many people have can be drawn together."""
    return min(1 << max(1, people // PEOPLE_A_BLOCK).bit_length() - 1, 1 + int(_ADDED * members / PIECE))


def _abreast(members: int, beside: int) -> int:
    """How many pieces a group has at most in either of ``two_layouts``: no more than ``beside``, and never neighbours."""
    return min(beside, max(1, (1 + -(-members // PIECE)) // 2))


def _bytes(*kinds: Any) -> tuple[int, ...]:
    return tuple(np.dtype(kind).itemsize for kind in kinds)


def _on_a_card(people: int, records: int, cards: int) -> tuple[int, int, int]:
    """Of the card among ``cards`` that has the most: its people in whole groups, the records that it multiplies at once, and in how many parts the pieces are shared."""
    chunks = -(-people // CHUNK)
    parts = min(cards, chunks)
    return -(-min(people, CHUNK * -(-chunks // parts)) // GROUP) * GROUP, PIECE * _abreast(records, drawn_at_once(records, people)), parts


def laid_out_bytes(people: int, records: int, covariates: int, columns: int, cards: int = 1) -> int:
    """The bytes of a ``LaidOut`` on each of ``cards``, for all samplers with these people and ``covariates``. The genotypes aren't in it, which give way."""
    whole, long, short, half, single, double = _bytes(np.int32, np.int64, np.int16, np.float16, np.float32, np.float64)
    own, width, parts = _on_a_card(people, records, cards)
    factors = 2 * max(columns, covariates) * max(own, width)
    products = half * (width * own + factors) + single * max(factors, width**2)
    tables = (short * PIECE**2 + whole * PIECE**2 // WORD) * -(-(1 + -(-records // PIECE)) // parts)
    # The arrays with one int32 a record: its place in its packed piece, its row, its way into the tile, its number, its place among the sums and where its
    # partners begin.
    return products + 2 * (tables + records * (6 * whole + 2 * single + 2 * long + double)) + single * covariates * own


def sampler_bytes(people: int, records: int, covariates: int, traits: int, chains: int, sets: int, numbers: int = 0, terms: int = 0, points: int = 0, lacked: int = 0, cards: int = 1) -> int:
    """The bytes of a ``CardSampler`` on each of ``cards``, beside what is laid out: so many ``chains`` of each trait, whose sums are in so many ``sets``, and the law's ``numbers``. A card has
    the sums of its own part of the records. So many of the traits have tables of their own: those ``lacked`` by some of the people, and all yes/no ones. These have so many ``terms`` of each record, and their draws are summed over so many ``points``, for every chain with a law of its own."""
    whole, single, double, byte = _bytes(np.int32, np.float32, np.float64, np.uint8)
    (own, width, parts), columns, laws = _on_a_card(people, records, cards), traits * chains, len(SUMS) + numbers
    kept = min(records, PIECE * -(-(-(-records // PIECE)) // parts))
    by_record = records * (single * (columns + traits * (2 + terms)) + whole + columns) + kept * single * laws * traits * sets
    crossing = 0 if parts == 1 else 2 * double
    by_group = columns * width * (2 * double + byte + single * (laws + points * (1 + numbers)) + crossing)
    # A trait's weights, start and target by person, and what a column's sums hold beside the covariates.
    by_person = own * (single * (columns + 3 * traits)) + double * columns * max(own // GROUP, -(-people // CHUNK)) * (3 + covariates)
    return by_record + by_group + by_person + tables_bytes(own, width, -(-width // PIECE // parts), PIECE, covariates, lacked)


def traits_within(limit: int, traits: int, people: int, records: int, covariates: int, chains: int, sets: int, **more: int) -> int:
    """How many of the ``traits``, which have the same covariates, each of the cards has room for at once in ``limit`` bytes, by ``laid_out_bytes`` and ``sampler_bytes``, which takes the
    rest: 0 where not even one has. How many chains a trait has doesn't give way, since its accuracy is made of them."""
    laid = lambda at_once: laid_out_bytes(people, records, covariates, at_once * chains, more.get("cards", 1))
    return next((at_once for at_once in range(traits, 0, -1) if laid(at_once) + sampler_bytes(people, records, covariates, at_once, chains, sets, **more) <= limit), 0)


class Layout:
    """The members in pieces of ``PIECE``, the first one of ``first`` members, and the pieces' correlations without what the ``covariates`` explain: traits with other
    covariates need a layout of their own. Member i is number ``group`` [i] of the ``packed`` records, or its negation where ``sign`` [i] is -1: a copy has its own effect.

    ``beside`` pieces, as far apart as they can be, are drawn at once from the same residuals, or fewer where neighbours would be among them: what they have in common
    isn't foreseen, so linked records must not be drawn at once. Copies can lie anywhere in the genome, so the pieces follow the packed records, and all members that stand for one lie side by side. Two records that are
    nearly the same mix well only inside one piece, so reads should take turns between layouts whose pieces end at other members.

    ``pieces`` are the numbers of each group's pieces, counted along the packed records, and ``numbers`` the members of each group, piece after piece. The card of a ``share`` draws
    the pieces ``own`` [group] of each, whose cards are ``homes`` [group][piece], and has the ``correlations`` and ``links`` of these alone (``Tables``). ``spans`` [group][card] are the members that each card draws. The card that
    draws a member in pieces which begin at the first one keeps its sums: ``kept`` are this card's, in their order, and ``seats`` [group] each member's place among them, -1 where
    another one keeps it. ``strays`` [group] are the members that another one draws here, by the drawing card and the keeping one.

    The people are the share's, and so are the ``genotypes``, whose arrays all layouts have together: one is read at a time."""

    def __init__(self, genotypes: CardGenotypes, group: np.ndarray, sign: np.ndarray, covariates: Covariates, first: int, beside: int, share: Share) -> None:
        cupy, people = genotypes.cupy, genotypes.counted
        bounds = np.array([0, *range(first, group.size, PIECE), group.size])
        pieces = bounds.size - 1
        groups = self.pieces = far_apart(pieces, min(beside, max(1, pieces // 2)))
        along = np.argsort(group, kind="stable")
        self.numbers = [np.concatenate([along[slice(*bounds[number : number + 2])] for number in numbers]) for numbers in groups]
        order = np.concatenate(self.numbers)
        self.genotypes = copy.copy(genotypes)
        self.genotypes.arrange([np.diff(bounds)[list(numbers)] for numbers in groups], group[order], sign[order])
        homes = self.homes = [np.array(numbers) * share.count // pieces for numbers in groups]
        borders = [np.searchsorted(home, np.arange(share.count + 1)).tolist() for home in homes]
        self.own = [slice(*border[share.number : share.number + 2]) for border in borders]
        self.spans = [
            [slice(group.starts[start], group.starts[stop]) for start, stop in zip(border[:-1], border[1:])] for group, border in zip(self.genotypes.groups, borders, strict=True)
        ]
        self.strays, keepers = [], np.arange(group.size) // PIECE * share.count // -(-group.size // PIECE)
        self.kept, seats = np.sort(along[keepers == share.number]), np.full(group.size, -1, dtype=np.int32)
        seats[self.kept] = np.arange(self.kept.size)
        self.seats = [cupy.asarray(seats[numbers]) for numbers in self.numbers]
        for numbers, home in zip(groups, homes, strict=True):
            keeper = np.concatenate([keepers[slice(*bounds[number : number + 2])] for number in numbers])
            pairs, begins, sizes = np.unique(np.repeat(home, np.diff(bounds)[list(numbers)]) * share.count + keeper, return_index=True, return_counts=True)
            by_pair = {divmod(pair, share.count): slice(begin, begin + size) for pair, begin, size in zip(pairs.tolist(), begins.tolist(), sizes.tolist(), strict=True)}
            self.strays.append({(drawing, keeping): here for (drawing, keeping), here in by_pair.items() if drawing != keeping})
        self.correlations = [cupy.empty((own.stop - own.start, PIECE, PIECE), dtype=np.int16) for own in self.own]
        self.links = [cupy.empty((own.stop - own.start, PIECE, PIECE // WORD), dtype=np.uint32) for own in self.own]
        padded = covariates.among(covariates.count).shape[1]
        everyone = cupy.zeros((1, padded), dtype=np.float32)
        everyone[:, :people] = 1.0
        alike = People(cupy, [covariates], everyone, cupy.zeros((1, padded), dtype=np.float32), np.zeros(1, dtype=np.int64), share)
        tables = Tables(self.genotypes, alike, PIECE)
        for group, home, own, correlations, links in zip(self.genotypes.groups, homes, self.own, self.correlations, self.links, strict=True):
            self.genotypes.open_group(group)
            tables.make(group, own, home, [0], correlations[None], links[None])
        self.members = [cupy.asarray(numbers, dtype=np.int32) for numbers in self.numbers]


def two_layouts(
    cupy: Any, people: int, packed: PackedGenotypes, means: np.ndarray, scales: np.ndarray, group: np.ndarray, sign: np.ndarray, covariates: Covariates, columns: int, beside: int,
    share: Share | None = None,
) -> list[Layout]:
    """``Layout`` s for samplers of at most so many ``columns`` to take turns, the second one's borders in the middle of the first one's pieces. ``people`` and ``packed`` are the
    share's, or everybody's."""
    genotypes = CardGenotypes(cupy, people, packed, means, scales, PIECE * _abreast(group.size, beside), max(columns, covariates.count))
    return [Layout(genotypes, group, sign, covariates, first, beside, share or alone(people)) for first in (PIECE, PIECE // 2)]


class LaidOut:
    """A fit's members in pieces for samplers of so many ``columns`` and traits that ``counted`` people have at least, on every card of its source: ``on_card`` has for each of ``shares.cards`` its ``covariates``, given as
    [person][covariate], and two layouts, the second one's borders in the middle of the first one's pieces. ``group`` and ``sign`` are as in ``Layout``."""

    def __init__(self, cupy: Any, held: HeldRecords, group: np.ndarray, sign: np.ndarray, covariates: np.ndarray, columns: int, counted: int) -> None:
        self.shares, broker, beside = Shares(cupy, held.devices, held.codes.people), current_broker(), drawn_at_once(group.size, counted)

        def lay(share: Share) -> tuple[Covariates, list[Layout]]:
            packed = held.packed
            if packed is None:
                # What the source has on this card, some records for all people, is there again when it is asked for.
                broker.evict_idle(device_pool(int(cupy.cuda.runtime.getDevice())))
                packed = PackedGenotypes(cupy, broker, held.codes, held.places, held.borders, share.people)
            own = Covariates(cupy, share.placed(cupy, covariates.T))
            return own, two_layouts(cupy, len(share.people), packed, held.means, held.scales, group, sign, own, columns, beside, share)

        self.on_card = self.shares.run(lay)

    def together(self, parts: Sequence[np.ndarray]) -> np.ndarray:
        """What each card's sampler has for the records that it keeps, ``parts`` [card][...][kept record], as [...][record]."""
        whole = np.empty((*parts[0].shape[:-1], sum(part.shape[-1] for part in parts)), dtype=parts[0].dtype)
        for part, (_covariates, layouts) in zip(parts, self.on_card, strict=True):
            whole[..., layouts[0].kept] = part
        return whole


def _own_tables(cupy: Any, state: People) -> tuple[list[int], np.ndarray]:
    """The first trait of each set of weights that aren't 1 for everybody, and which of these sets each trait goes by [trait], -1 for none."""
    weights, share, said = state.weights, state.share, to_host(state.weighted)
    alike = to_host(share.total(cupy.count_nonzero(weights == 1.0, axis=1))) == share.everybody
    first, places = list[int](), np.full(len(alike), -1)

    def same(one: int, other: int) -> bool:
        return np.array_equal(said[one], said[other]) and int(share.total(cupy.count_nonzero(weights[one] != weights[other]))) == 0

    for trait in np.flatnonzero(~alike).tolist():
        places[trait] = next((number for number, other in enumerate(first) if same(trait, other)), len(first))
        if places[trait] == len(first):
            first.append(trait)
    return first, places


def squares(cupy: Any, layout: Layout, people: People) -> Any:
    """Every record's x'Wx without the covariates' part [record][trait]."""
    out = cupy.empty((sum(members.size for members in layout.members), people.weights.shape[0]), dtype=np.float32)
    for members, (_here, found, _regressions) in zip(layout.members, layout.genotypes.squares(people), strict=True):
        out[members] = found
    return out


@dataclass(frozen=True)
class Likelihoods:
    """What the people say of each record's effect on yes/no traits, written about effects that all chains of a trait share (``yes_no_terms``): ``terms`` [record][law][``CURVE``], on the card in
    float32, each in its record's own unit. ``reach`` and ``gain`` [law], on the host, are the largest of any record: how many units its best effect is from none, beside no other effects or
    beside those it is written about, and how many nats that effect wins. A trait's laws have the same."""

    terms: Any
    reach: np.ndarray
    gain: np.ndarray

    @classmethod
    def of(cls, cupy: Any, records: int, laws: int) -> Likelihoods:
        """Of so many ``laws``, before the people have said anything."""
        return cls(cupy.empty((records, laws, len(CURVE)), dtype=np.float32), np.zeros(laws), np.zeros(laws))

    def tell(self, cupy: Any, layout: Layout, people: People, squares: Any, about: LogOdds, effects: Any, laws: slice) -> None:
        """What the ``people``, who have the weights of the log odds that the likelihoods are written ``about``, say there, for a run of the ``laws``: as many of each trait. ``squares``
        [record][trait] are the records' at these weights, and ``effects`` [record][column] those in the log odds: the mean of each trait's columns. Both are on the card in float32."""
        chance, traits, terms = about.chance, len(about.chance), self.terms[:, laws]
        # The fourth derivative of log(1 + e^eta) is p (1 - p) (1 - 6 p (1 - p)).
        columns = cupy.concatenate([people.weights, people.weights * (1.0 - 2.0 * chance), people.weights * (1.0 - 6.0 * chance * (1.0 - chance)), about.pull])
        totals = people.share.sum_of_chunks(cupy, by_chunk(cupy, columns, cupy.ones_like(columns[:1])))[:, 0]
        each, chains, far = terms.shape[1] // traits, effects.shape[1] // traits, []
        for group, members, sums in zip(layout.genotypes.groups, layout.members, layout.genotypes.powers(people, columns), strict=True):
            farthest = cupy.empty((2, members.size, traits), dtype=np.float32)
            kernel("yes_no", "terms", SIZES=_LANES, NODES=1, ACTING=0, NUMBERS=0)((-(-members.size * traits // _THREADS),), (_THREADS,), (
                sums, totals, squares, members, group.means, group.scales, effects, np.int64(effects.strides[0] // effects.itemsize), np.int32(chains), terms, np.int64(self.terms.shape[1]),
                np.int32(each), farthest, np.int32(members.size), np.int32(traits),
            ))
            far.append(farthest.max(axis=1))
        self.reach[laws], self.gain[laws] = np.repeat(to_host(cupy.stack(far).max(axis=0)), each, axis=1)


class _Points(NamedTuple):
    """Where the wide nodes of yes/no traits are summed in one read: ``count`` points from 0 on for each trait, ``far`` and ``apart`` [trait][point] on the card, and the ``laws``, a trait at one
    size each, with their ``traits`` and ``sizes`` [law] there and the law of each column, ``law_of``."""

    count: int
    far: Any
    apart: Any
    laws: int
    traits: Any
    sizes: Any
    law_of: Any


@dataclass(frozen=True)
class Prior:
    """Each trait's law of the effects and what its data weigh, on the card: ``squares`` and ``log_scale`` [record][trait], ``density`` [trait][class][node] and ``node_exp``
    [trait][node], a node's weight and its variance over ``exp(log_scale)`` at a size of 0, all in float32, and ``classes`` [record] in int32.

    ``acting`` [record][trait], ``acts`` [trait][node] and ``rates`` and ``stretches`` [trait][number][node], in float32: as in ``visits.Law``. With ``likelihoods`` all
    traits are yes/no ones, whose noise is 1."""

    squares: Any
    log_scale: Any
    classes: Any
    density: Any
    node_exp: Any
    acting: Any = None
    acts: Any = None
    rates: Any = None
    stretches: Any = None
    likelihoods: Likelihoods | None = None


class Own(NamedTuple):
    """What a fit has of a sampler."""

    columns: slice
    sets: slice


EVERY = Own(slice(None), slice(None))


class CardSampler:
    """Chains over ``layouts``, which take turns, from the effects [record][column], in float32, whose residuals ``state`` holds: ``piece_chains.PieceChains`` on a card.

    ``names`` [column][2] are each column's trait and chain: with the ``seed`` they alone decide its random numbers. ``paired``: chains 2m and 2m + 1 take those of the first, the second one with the normal
    numbers' signs turned, as in ``PieceChains``. ``sets`` [column]: the set of ``sums`` that it adds to,
    [``SUMS`` and then the law's ``numbers``][kept record][set]. At a read a chain goes ``before`` times through a piece and then ``passes`` times more, which count. ``sizes``
    [column] is what a chain adds to the log variance of all its effects. The ``prior`` may be another one at every read.

    Fits side by side have a run of columns each, and of sets: ``Own`` names them. What a fit is told or changes is then its own, and its columns move only at its own reads.

    Where ``state`` has one card's share of the people, every card has such a sampler of its own, and all are called together with the same numbers. The sums are of the records ``kept`` here: all, on one card."""

    def __init__(
        self, cupy: Any, layouts: Sequence[Layout], state: People, prior: Prior, effect: Any, *, names: np.ndarray, sets: np.ndarray, passes: int, seed: int,
        before: int = 0, numbers: int = 0, paired: bool = False,
    ) -> None:
        self.layouts, self.state, self.prior, self.effect, self.sizes = layouts, state, prior, effect, np.zeros(effect.shape[1])
        self._owner = to_host(state.owner)
        self._sets, self._chains = cupy.asarray(sets, dtype=np.int32), np.bincount(sets)
        numbered = np.column_stack([names, np.ones(len(names), dtype=np.int64)])  # whose random numbers each column takes, and the sign of its normal ones
        if paired:
            first = numbered[::2]
            if np.any(first[:, 1] % 2) or not np.array_equal(numbered[1::2], first + [0, 1, 0]) or not np.array_equal(sets[::2], sets[1::2]):
                raise ValueError("a pair is two chains of one trait beside each other, with an even number and the next one, that add to one set")
            numbered[1::2] = first * [1, 1, -1]
        self._names = cupy.asarray(numbered, dtype=np.int32)
        self.kept, self._visits = layouts[0].kept, [np.zeros((len(layout.members), self._chains.size), dtype=np.int64) for layout in layouts]
        """How often each of a set's chains has added the laws of a layout's group, on whichever card."""
        self._cupy, self._before, self._passes, self._numbers, self._seed, self.reads = cupy, before, passes, numbers, seed, np.zeros(effect.shape[1], dtype=np.int64)
        self.weighed()
        longest = effect.shape[1] * max(members.size for layout in layouts for members in layout.members)
        self._products, self._steps, self._laws = cupy.empty(longest), cupy.empty(longest), cupy.empty((len(SUMS) + numbers) * longest, dtype=np.float32)
        self._nodes = cupy.empty(longest, dtype=np.uint8)

    def weighed(self) -> None:
        """The traits' tables go by the people's weights as they are now: to be called once these have changed."""
        own, self._table_of = _own_tables(self._cupy, self.state)
        self._tables = Tables(self.layouts[0].genotypes, self.state, own, PIECE) if own else None
        together = self._table_of[self._owner]
        blocks = [np.pad(columns, (0, -columns.size % _WARPS), constant_values=-1) for columns in (np.flatnonzero(together == table) for table in np.unique(together))]
        # The columns that are drawn in one block [block][warp], -1 for none: all of them go by the same table.
        self._seats = self._cupy.asarray(np.concatenate(blocks).reshape(-1, _WARPS), dtype=np.int32)

    @cached_property
    def sums(self) -> Any:
        """Made when a read first adds to them: with many traits they are most of what a sampler holds."""
        return self._cupy.zeros((len(SUMS) + self._numbers, self.kept.size, self._chains.size), dtype=np.float32)

    def visits(self, own: Own = EVERY) -> np.ndarray:
        """How often each of a set's chains has added a record's laws [set][record]."""
        found = np.zeros((self._visits[0][:, own.sets].shape[1], self.effect.shape[0]), dtype=np.int64)
        for layout, visits in zip(self.layouts, self._visits, strict=True):
            for members, count in zip(layout.numbers, visits[:, own.sets], strict=True):
                found[:, members] += count[:, None]
        return found

    def restart(self, own: Own = EVERY) -> None:
        """The sums begin again: what came before was the way there."""
        if own == EVERY:
            vars(self).pop("sums", None)
        elif "sums" in vars(self):
            self.sums[:, :, own.sets] = 0.0
        for visits in self._visits:
            visits[:, own.sets] = 0

    def averages(self, own: Own = EVERY) -> np.ndarray:
        """[set][``SUMS`` and then the law's numbers][kept record], on the host: the sums over the passes since ``restart``. A record that no read has moved has none."""
        with np.errstate(invalid="ignore"):
            return np.moveaxis(to_host(self.sums[:, :, own.sets]), 2, 0) / (self._chains[own.sets, None] * self.visits(own)[:, self.kept]).astype(np.float32)[:, None]

    def states(self, own: Own = EVERY) -> np.ndarray:
        """The effects as they stand of every chain [column][record], on the host."""
        return to_host(self.effect[:, own.columns]).T

    def above(self, own: Own = EVERY) -> np.ndarray:
        """How many of the chains have each effect above 0 [record], on the host."""
        return to_host(self._cupy.count_nonzero(self.effect[:, own.columns] > 0.0, axis=1))

    def held(self, own: Own = EVERY) -> dict[str, np.ndarray]:
        """All that chains of the same names, seed and laws need to ``go_on`` elsewhere to the bit. Of several cards each has its own people's ``residuals`` [column][person] and its own records'
        ``sums`` [number][set][kept record]."""
        found = {"effect": self.states(own), "residuals": to_host(self.state.residuals[own.columns, : len(self.state.share.people)])}
        if "sums" in vars(self):
            found["sums"] = to_host(self.sums[:, :, own.sets]).swapaxes(1, 2)
        visits = {f"visits of layout {number}": values[:, own.sets].copy() for number, values in enumerate(self._visits)}
        return found | visits | {"sizes": self.sizes[own.columns].copy(), "reads": self.reads[own.columns].copy()}

    def go_on(self, held: Mapping[str, np.ndarray], own: Own = EVERY) -> None:
        """From what chains like the ``own`` ones ``held``, with the residuals of everybody and the sums of all records."""
        self.restart(own)
        self.effect[:, own.columns] = self._cupy.asarray(held["effect"].T)
        self.state.residuals[own.columns] = self.state.share.placed(self._cupy, held["residuals"])
        if "sums" in held:
            self.sums[:, :, own.sets] = self._cupy.asarray(held["sums"][:, :, self.kept].swapaxes(1, 2))
        for number, visits in enumerate(self._visits):
            visits[:, own.sets] = held[f"visits of layout {number}"]
        self.sizes[own.columns], self.reads[own.columns] = held["sizes"], held["reads"]

    def rounds(self, share: int) -> list[range]:
        """The first layout's groups in so many sets, or as many as there are groups, each spread over the genome: a ``part`` for one read each."""
        groups = len(self.layouts[0].members)
        return [range(first, groups, share) for first in range(min(share, groups))]

    def _launch(self, name: str, points: int = 0) -> Any:
        return kernel("draw", name, WIDTH=PIECE, SIZES=points, **self._made_of())

    def _made_of(self) -> dict[str, int]:
        """The constants of a kernel that reads the laws."""
        return {"NODES": self.prior.density.shape[2], "ACTING": int(self.prior.acting is not None), "NUMBERS": self._numbers}

    def _points(self, likelihoods: Likelihoods) -> _Points:
        """They go out to where the widest node of any record has lost what its likelihood wins there, and what ``DEVIATIONS`` cost."""
        cupy, prior, traits = self._cupy, self.prior, len(likelihoods.reach)
        ratio = cupy.ReductionKernel("T scale, T square, T unit", "T largest", "scale + log(square / unit)", "a > b ? a : b", "-__int_as_float(0x7F800000)", "largest", "largest_ratio")
        largest = to_host(ratio(prior.log_scale, prior.squares, likelihoods.terms[:, :, CURVE.index("square")], axis=0)).astype(np.float64)
        size, there = np.full(traits, -np.inf), np.any(to_host(prior.density) > 0.0, axis=1)
        np.maximum.at(size, self._owner, self.sizes)
        widest = np.exp(largest + size) * np.where(there, to_host(prior.node_exp), 0.0).max(axis=1)
        found = [_points(reach + BEYOND, end) for reach, end in zip(likelihoods.reach, np.sqrt((DEVIATIONS**2 + 2.0 * likelihoods.gain) * widest), strict=True)]
        count = -(-max(far.size for far, _apart in found) // _LANES) * _LANES
        filled = np.zeros((2, traits, count), dtype=np.float32)
        for trait, own in enumerate(found):
            filled[:, trait, : own[0].size] = own
        laws, law_of = np.unique(np.column_stack([self._owner, self.sizes]), axis=0, return_inverse=True)
        owner, sizes = cupy.asarray(laws[:, 0], dtype=np.int32), cupy.asarray(laws[:, 1])
        return _Points(count, *cupy.asarray(filled), len(laws), owner, sizes, cupy.asarray(law_of.ravel(), dtype=np.int32))

    def resize(self, factors: np.ndarray, targets: Any) -> None:
        """All effects of each chain times its factor, and their variances times its square. ``targets`` [trait][person]: the residuals without any effect."""
        on_card, residuals = self._cupy.asarray(factors, dtype=np.float64), self.state.residuals
        self._launch("resize")((factors.size,), (_THREADS,), (residuals, targets, on_card, self.state.owner, np.int32(residuals.shape[1])))
        self.effect *= on_card.astype(np.float32)
        self.sizes += 2.0 * np.log(factors)

    def measured(self, targets: Any) -> np.ndarray:
        """r'W^-1 r and r'W^-1 target of each chain [2][column]: with the target's own they give the noise and what a factor of the effects changes."""
        residuals, chunks = self.state.residuals, -(-self.state.residuals.shape[1] // CHUNK)
        found = self._cupy.empty((chunks, 2, self.sizes.size))
        self._launch("measure")((self.sizes.size, chunks), (_THREADS,), (
            residuals, targets, self.state.weights, self.state.owner, np.int32(residuals.shape[1]), np.int32(self.sizes.size), found,
        ))
        return to_host(self.state.share.sum_of_chunks(self._cupy, found))

    def _hand_over(self, laws: Any, strays: dict[tuple[int, int], slice]) -> None:
        """The ``laws`` [law][column][record] that this card has drawn for another one's sums go there: a record's sums are added on one card, in the order of the reads."""
        share = self.state.share
        given = {keeping: here for (drawing, keeping), here in strays.items() if drawing == share.number}
        came = share.swap([laws[:, :, given[other]] if other in given else None for other in range(share.count)])
        for here in given.values():
            laws[:, :, here] = 0.0
        for (drawing, keeping), here in strays.items():
            if keeping == share.number:
                laws[:, :, here] = came[drawing]

    def add_up(self, layout: Layout, number: int, laws: Any, sums: Any) -> None:
        """Adds what ``read`` gives to a ``gather`` to ``sums`` [number][kept record][set], as many of the numbers as these have."""
        members = layout.members[number].size
        self._launch("add_up")((-(-members // _THREADS), sums.shape[0]), (_THREADS,), (
            laws, layout.seats[number], self._sets, sums, np.int64(self.kept.size), np.int32(members), np.int32(self.sizes.size), np.int32(self._chains.size),
        ))

    def _tables_of(self, layout: Layout, number: int, moving: np.ndarray) -> tuple[Any, Any, tuple[Any, ...]]:
        """Where the correlations and the links are that each trait goes by [trait], in a group that is open: everybody's, or made now for one that has its own and whose chains move. And what
        was made, to be held until the draw has begun: once it is given back, an exchange between cards can write over it."""
        cupy, own = self._cupy, layout.own[number]
        places = np.array([[held.data.ptr] * self._table_of.size for held in (layout.correlations[number], layout.links[number])], dtype=np.uint64)
        asked = np.unique(self._table_of[self._owner[moving]])
        made: tuple[Any, ...] = ()
        if (asked := asked[asked >= 0]).size:
            made = tuple(cupy.empty((asked.size, own.stop - own.start, PIECE, wide), dtype=kind) for wide, kind in ((PIECE, np.int16), (PIECE // WORD, np.uint32)))
            self._tables.make(layout.genotypes.groups[number], own, layout.homes[number], asked.tolist(), *made)
            which = np.searchsorted(asked, self._table_of)
            for trait in np.flatnonzero(np.isin(self._table_of, asked)):
                places[:, trait] = [held[which[trait]].data.ptr for held in made]
        return *cupy.asarray(places), made

    def read(
        self, noise: np.ndarray, part: Sequence[int] | None = None, gather: Callable[[Layout, int, Any], None] | None = None, moves: np.ndarray | None = None,
    ) -> None:
        """Every chain's effects drawn anew at its ``noise`` [column], and the residuals that they leave. Only a ``part`` of the first layout's groups moves, or all. Only the chains move that
        ``moves`` [column] names, or all: whole sets, all after equally many reads or in a ``part``. The others stay as they are, to the bit.

        ``gather`` takes what the sums and the visits else would count: the layout, the number of a group in it, and the sums of that group's laws over the passes,
        [``SUMS`` and then the law's numbers][column][record of the group], which the next group's replace. They are 0 at the records whose sums another card keeps, and for chains that stay."""
        moving = np.ones(self.sizes.size, dtype=bool) if moves is None else moves
        turn = np.zeros(1, dtype=np.int64) if part is not None else np.unique(self.reads[moving] % len(self.layouts))
        if turn.size != 1:
            raise ValueError("the chains that move at a read are at different layouts")
        layout, state, prior = self.layouts[int(turn[0])], self.state, self.prior
        genotypes, columns, turns, laws = layout.genotypes, self.sizes.size, self._before + self._passes, len(SUMS) + self._numbers
        noises, sizes = self._cupy.asarray(noise, dtype=np.float64), self._cupy.asarray(self.sizes)
        first_pass, counted = self._cupy.asarray(np.where(moving, self.reads * turns, -1), dtype=np.int32), np.bincount(to_host(self._sets), moving, self._chains.size) > 0.0
        nowhere = np.uint64(0)
        more = [nowhere if values is None else values for values in (prior.acting, prior.acts, prior.rates, prior.stretches)]  # an address, or none
        points, told = (0, (nowhere, nowhere, nowhere, nowhere)), None
        if (likelihoods := prior.likelihoods) is not None:
            if np.any(noise != 1.0):
                raise ValueError("a yes/no trait's noise is in its weights")
            told = self._points(likelihoods)
            longest = max(spans[state.share.number].stop - spans[state.share.number].start for spans in layout.spans)
            masses = self._cupy.empty(told.laws * longest * told.count * (1 + self._numbers), dtype=np.float32)
            points = told.count, (likelihoods.terms, told.far, masses, told.law_of)
        genotypes.begin(state)
        for number in range(len(layout.members)) if part is None else part:
            group, members, own, spans = genotypes.groups[number], layout.members[number], layout.own[number], layout.spans[number]
            count = np.int32(members.size)
            products, steps = (held[: columns * members.size].reshape(columns, members.size) for held in (self._products, self._steps))
            drawn = self._laws[: laws * columns * members.size].reshape(laws, columns, members.size)
            genotypes.open_group(group)
            genotypes.back(group, state, products, spans=spans)
            tables, links, made = self._tables_of(layout, number, moving)
            if state.share.count > 1:
                drawn[...] = 0.0
            if own.start < own.stop:
                here = members[spans[state.share.number]]
                if told is not None:
                    kernel("yes_no", "masses", SIZES=told.count, **self._made_of())((-(-told.laws * here.size * told.count // _THREADS),), (_THREADS,), (
                        here, prior.squares, prior.log_scale, likelihoods.terms, prior.classes, prior.density, prior.node_exp, *more, told.far, told.apart, told.traits, told.sizes, masses,
                        np.int32(here.size), np.int32(told.laws), np.int32(prior.density.shape[0]), np.int32(prior.density.shape[1]),
                    ))
                self._launch("draw", points[0])((len(self._seats), own.stop - own.start), (_THREADS,), (
                    self._seats, products, self._nodes, tables, group.places[own.start :], members, prior.squares, prior.log_scale, prior.classes, prior.density, prior.node_exp, noises,
                    sizes, state.owner, self._names, *more, *points[1], np.int32(here.size), links, self.effect, steps, drawn, count, np.int32(columns),
                    np.int32(prior.density.shape[0]), np.int32(prior.density.shape[1]), np.int32(self._before), np.int32(self._passes), first_pass, np.uint64(self._seed),
                ))
            del made
            if strays := layout.strays[number]:
                self._hand_over(drawn, strays)
            if gather is not None:
                gather(layout, number, drawn)
            else:
                self.add_up(layout, number, drawn, self.sums)
                self._visits[int(turn[0])][number, counted] += self._passes
            state.share.hand_round(steps, spans)
            self._launch("take")((columns,), (_THREADS,), (members, group.scales, self.effect, steps, count, np.int32(columns)))
            genotypes.there(group, steps, state)
        genotypes.settle(state, 0)
        self.reads[moving] += 1
