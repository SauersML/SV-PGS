"""The posterior of many traits' effects by sampling, several chains of each side by side on one card (``cuda/draw.cu``).

A read of the genotypes draws every effect of every chain given all others, as often as wanted inside each piece. The genotypes, the tables of correlations, the effects, the residuals
and the random numbers stay on the card. A column is one chain of one trait: chains share their trait's people, covariates, squares and prior."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, NamedTuple

import numpy as np

from sv_pgs.card_genotypes import CardGenotypes, Covariates, People, far_apart
from sv_pgs.card_sweep import CardSweeps
from sv_pgs.cuda import kernel
from sv_pgs.memory_broker import to_host
from sv_pgs.packed_genotypes import PackedGenotypes
from sv_pgs.piece_chains import LINKED, SUMS
from sv_pgs.piece_sweeps import _UNIT, PIECE
from sv_pgs.yes_no_terms import BEYOND, CURVE, DEVIATIONS, Reference, _points

_THREADS = 256
_LANES = 32


class Layout:
    """The members in pieces of ``PIECE``, the first one of ``first`` members, and the pieces' correlations without what the ``covariates`` explain: traits with other
    covariates need a layout of their own. Member i is number ``group`` [i] of the ``packed`` records, or its negation where ``sign`` [i] is -1: a copy has its own effect.

    ``beside`` pieces, as far apart as they can be, are drawn at once from the same residuals, or fewer where neighbours would be among them: what they have in common
    isn't foreseen, so linked records must not be drawn at once. Copies can lie anywhere in the genome, so the pieces follow the packed records, and all members that stand for one lie side by side. Two records that are
    nearly the same mix well only inside one piece, so reads should take turns between layouts whose pieces end at other members.

    ``pieces`` are the numbers of each group's pieces, counted along the packed records, and ``numbers`` the members of each group, piece after piece."""

    def __init__(
        self, cupy: Any, people: int, packed: PackedGenotypes, means: np.ndarray, scales: np.ndarray, group: np.ndarray, sign: np.ndarray,
        covariates: Covariates, columns: int, first: int, beside: int,
    ) -> None:
        bounds = np.array([0, *range(first, group.size, PIECE), group.size])
        pieces = bounds.size - 1
        groups = self.pieces = far_apart(pieces, min(beside, max(1, pieces // 2)))
        along = np.argsort(group, kind="stable")
        self.numbers = [np.concatenate([along[slice(*bounds[number : number + 2])] for number in numbers]) for numbers in groups]
        order = np.concatenate(self.numbers)
        self.genotypes = CardGenotypes(cupy, people, packed, means, scales, PIECE * max(map(len, groups)), columns)
        self.genotypes.arrange([np.diff(bounds)[list(numbers)] for numbers in groups], group[order], sign[order])
        self.correlations = CardSweeps(cupy, self.genotypes, PIECE, 1).correlations
        padded = covariates.among(covariates.count).shape[1]
        everyone = cupy.zeros((1, padded), dtype=np.float32)
        everyone[:, :people] = 1.0
        alike = People(cupy, [covariates], everyone, cupy.zeros((1, padded), dtype=np.float32), np.zeros(1, dtype=np.int64))
        for own, tables, (_here, found, regressions) in zip(self.genotypes.groups, self.correlations, self.genotypes.squares(alike), strict=True):
            _take_covariates_out(cupy, own.starts, tables, found[:, 0], regressions[:, 0], alike.grams[0])
        self.members = [cupy.asarray(numbers, dtype=np.int32) for numbers in self.numbers]
        self.partners = [_partners(cupy, own.starts, tables) for own, tables in zip(self.genotypes.groups, self.correlations, strict=True)]


def _take_covariates_out(cupy: Any, starts: Sequence[int], tables: Any, squares: Any, regressions: Any, gram: np.ndarray) -> None:
    """The raw correlations in ``tables`` become those of what the covariates leave of the records: their ``squares``, their ``regressions`` on the covariates and
    the covariates' own products ``gram`` say what goes. A record of which nothing is left has none."""
    values, vectors = np.linalg.eigh(gram)
    explained = regressions.astype(np.float64) @ cupy.asarray(vectors * np.sqrt(np.maximum(values, 0.0)))
    whole = cupy.sqrt(squares + cupy.sum(explained**2, axis=1))
    per_left = cupy.where(squares > 0.0, 1.0 / cupy.sqrt(cupy.where(squares > 0.0, squares, 1.0)), 0.0)
    for table, start, stop in zip(tables, starts[:-1], starts[1:], strict=True):
        here, own = slice(start, stop), table[: stop - start, : stop - start]
        left = own * whole[here, None] * whole[here] * _UNIT - explained[here] @ explained[here].T
        own[...] = cupy.rint(cupy.clip(left * per_left[here, None] * per_left[here], -1.0, 1.0) / _UNIT).astype(np.int16)


def _partners(cupy: Any, starts: Sequence[int], tables: Any) -> tuple[Any, Any]:
    """Where each record's partners for a trade begin [record of the group + 1], and all of them, as places in their piece."""
    counts, partners = [cupy.zeros(1, dtype=np.int64)], []
    for table, count in zip(tables, np.diff(starts).tolist(), strict=True):
        near = cupy.abs(table[:count, :count].astype(np.int32)) > int(LINKED / _UNIT)
        cupy.fill_diagonal(near, False)
        counts.append(near.sum(axis=1))
        partners.append(cupy.nonzero(near)[1].astype(np.int16))
    return cupy.cumsum(cupy.concatenate(counts)).astype(np.int32), cupy.concatenate(partners)


def squares(cupy: Any, layout: Layout, people: People) -> Any:
    """Every record's x'Wx without the covariates' part [record][trait]."""
    out = cupy.empty((sum(members.size for members in layout.members), people.weights.shape[0]), dtype=np.float32)
    for members, (_here, found, _regressions) in zip(layout.members, layout.genotypes.squares(people), strict=True):
        out[members] = found
    return out


@dataclass(frozen=True)
class Likelihoods:
    """What the people say of each record's effect on yes/no traits, written about effects that all chains of a trait share (``yes_no_terms``): ``terms`` [record][trait][``CURVE``], on the card in
    float32, each in its record's own unit. ``reach`` and ``gain`` [trait], on the host, are the largest of any record: how many units its best effect is from none, beside no other effects or
    beside those it is written about, and how many nats that effect wins."""

    terms: Any
    reach: np.ndarray
    gain: np.ndarray


def likelihoods(cupy: Any, layout: Layout, people: People, squares: Any, references: Sequence[Reference], effects: Any) -> Likelihoods:
    """What the ``people``, who have the weights of the traits' ``references``, say about these. ``squares`` [record][trait] are the records' at these weights, and ``effects`` [record][trait] what the
    references are written about, both on the card in float32."""
    def placed(name: str) -> Any:
        values = cupy.zeros(people.weights.shape, dtype=np.float32)
        for row, own in zip(values, references, strict=True):
            row[: own.predictor.size] = cupy.asarray(getattr(own, name))
        return values

    chance, traits = placed("chance"), len(references)
    columns = cupy.concatenate([people.weights, people.weights * (1.0 - 2.0 * chance), people.weights * (1.0 - 6.0 * chance * (1.0 - chance)), placed("pull")])
    totals = cupy.sum(columns, axis=1, dtype=np.float64)
    terms, far = cupy.empty((*squares.shape, len(CURVE)), dtype=np.float32), []
    for group, members, sums in zip(layout.genotypes.groups, layout.members, layout.genotypes.powers(people, columns), strict=True):
        farthest = cupy.empty((2, members.size, traits), dtype=np.float32)
        kernel("yes_no", "terms", SIZES=_LANES, NODES=1, ACTING=0, NUMBERS=0)((-(-members.size * traits // _THREADS),), (_THREADS,), (
            sums, totals, squares, members, group.means, group.scales, effects, terms, farthest, np.int32(members.size), np.int32(traits),
        ))
        far.append(farthest.max(axis=1))
    reach, gain = to_host(cupy.stack(far).max(axis=0)).astype(np.float64)
    return Likelihoods(terms, reach, gain)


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

    ``acting`` [record][trait], ``acts`` [trait][node] and ``rates`` and ``stretches`` [trait][number][node], in float32: as in ``piece_chains.Law``. With ``likelihoods`` all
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


class CardSampler:
    """Chains over ``layouts``, which take turns, from the effects [record][column], in float32, whose residuals ``state`` holds: ``piece_chains.PieceChains`` on a card.

    ``names`` [column][2] are each column's trait and chain: with the ``seed`` they alone decide its random numbers. ``sets`` [column]: the set of ``sums`` that it adds to,
    [``SUMS`` and then the law's ``numbers``][record][set]. At a read a chain goes ``before`` times through a piece and then ``passes`` times more, which count. ``sizes``
    [column] is what a chain adds to the log variance of all its effects. The ``prior`` may be another one at every read."""

    def __init__(
        self, cupy: Any, layouts: Sequence[Layout], state: People, prior: Prior, effect: Any, *, names: np.ndarray, sets: np.ndarray, passes: int, seed: int,
        before: int = 0, numbers: int = 0,
    ) -> None:
        self.layouts, self.state, self.prior, self.effect, self.sizes = layouts, state, prior, effect, np.zeros(effect.shape[1])
        self._owner = to_host(state.owner)
        self._names, self._sets, self._chains = cupy.asarray(names, dtype=np.int32), cupy.asarray(sets, dtype=np.int32), np.bincount(sets)
        self.visits = np.zeros(effect.shape[0], dtype=np.int64)
        """How often each of a set's chains has added a record's laws."""
        self._cupy, self._before, self._passes, self._numbers, self._seed, self.reads = cupy, before, passes, numbers, seed, 0
        longest = effect.shape[1] * max(members.size for layout in layouts for members in layout.members)
        self._products, self._steps, self._laws = cupy.empty(longest), cupy.empty(longest), cupy.empty((len(SUMS) + numbers) * longest, dtype=np.float32)

    @cached_property
    def sums(self) -> Any:
        """Made when a read first adds to them: with many traits they are most of what a sampler holds."""
        return self._cupy.zeros((len(SUMS) + self._numbers, self.effect.shape[0], self._chains.size), dtype=np.float32)

    def restart(self) -> None:
        """The sums begin again: what came before was the way there."""
        vars(self).pop("sums", None)
        self.visits[:] = 0

    def averages(self) -> np.ndarray:
        """[set][``SUMS`` and then the law's numbers][record], on the host: the sums over the passes since ``restart``. A record that no read has moved has none."""
        with np.errstate(invalid="ignore"):
            return np.moveaxis(to_host(self.sums), 2, 0) / (self._chains[:, None, None] * self.visits).astype(np.float32)

    def states(self) -> np.ndarray:
        """Every chain's effects as they stand [column][record], on the host."""
        return to_host(self.effect).T

    def held(self) -> dict[str, np.ndarray]:
        """All that chains of the same names, seed and laws need to ``go_on`` elsewhere to the bit."""
        on_card = {"effect": self.effect, "residuals": self.state.residuals}
        if "sums" in vars(self):
            on_card["sums"] = self.sums
        return {name: to_host(values) for name, values in on_card.items()} | {"sizes": self.sizes.copy(), "visits": self.visits.copy(), "reads": np.array(self.reads)}

    def go_on(self, effect: np.ndarray, residuals: np.ndarray, sizes: np.ndarray, visits: np.ndarray, reads: int, sums: np.ndarray | None = None) -> None:
        self.restart()
        for own, values in ((self.effect, effect), (self.state.residuals, residuals), *([] if sums is None else [(self.sums, sums)])):
            own[...] = self._cupy.asarray(values)
        self.sizes[:], self.visits[:], self.reads = sizes, visits, int(reads)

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
        residuals, found = self.state.residuals, self._cupy.empty((2, self.sizes.size))
        self._launch("measure")((self.sizes.size,), (_THREADS,), (
            residuals, targets, self.state.weights, self.state.owner, np.int32(residuals.shape[1]), np.int32(self.sizes.size), found,
        ))
        return to_host(found)

    def read(self, noise: np.ndarray, part: Sequence[int] | None = None, gather: Callable[[Layout, int, Any], None] | None = None) -> None:
        """Every chain's effects drawn anew at its ``noise`` [column], and the residuals that they leave. Only a ``part`` of the first layout's groups moves, or all.

        ``gather`` takes what the sums and the visits else would count: the layout, the number of a group in it, and the sums of that group's laws over the passes,
        [``SUMS`` and then the law's numbers][column][record of the group], which the next group's replace."""
        layout, state, prior = self.layouts[self.reads % len(self.layouts) if part is None else 0], self.state, self.prior
        genotypes, (records, columns), turns, laws = layout.genotypes, self.effect.shape, self._before + self._passes, len(SUMS) + self._numbers
        noises, sizes, set_count = self._cupy.asarray(noise, dtype=np.float64), self._cupy.asarray(self.sizes), np.int32(self._chains.size)
        nowhere = np.uint64(0)
        more = [nowhere if values is None else values for values in (prior.acting, prior.acts, prior.rates, prior.stretches)]  # an address, or none
        points, told = (0, (nowhere, nowhere, nowhere, nowhere)), None
        if (likelihoods := prior.likelihoods) is not None:
            if np.any(noise != 1.0):
                raise ValueError("a yes/no trait's noise is in its weights")
            told = self._points(likelihoods)
            masses = self._cupy.empty(told.laws * max(members.size for members in layout.members) * told.count * (1 + self._numbers), dtype=np.float32)
            points = told.count, (likelihoods.terms, told.far, masses, told.law_of)
        genotypes.begin(state)
        for number in range(len(layout.members)) if part is None else part:
            group, members = genotypes.groups[number], layout.members[number]
            count = np.int32(members.size)
            genotypes.open_group(group)
            genotypes.back(group, state, self._products)
            if told is not None:
                kernel("yes_no", "masses", SIZES=told.count, **self._made_of())((-(-told.laws * members.size * told.count // _THREADS),), (_THREADS,), (
                    members, prior.squares, prior.log_scale, likelihoods.terms, prior.classes, prior.density, prior.node_exp, *more, told.far, told.apart, told.traits, told.sizes, masses,
                    count, np.int32(told.laws), np.int32(prior.density.shape[0]), np.int32(prior.density.shape[1]),
                ))
            self._launch("draw", points[0])((columns, len(group.blocks)), (_THREADS,), (
                self._products, layout.correlations[number], group.places, members, prior.squares, prior.log_scale, prior.classes, prior.density, prior.node_exp, noises, sizes,
                state.owner, self._names, *more, *points[1], count, *layout.partners[number], self.effect, self._steps, self._laws, count, np.int32(columns), np.int32(prior.density.shape[0]),
                np.int32(prior.density.shape[1]), np.int32(self._before), np.int32(self._passes), np.int32(self.reads * turns), np.uint64(self._seed),
            ))
            if gather is not None:
                gather(layout, number, self._laws[: laws * columns * members.size].reshape(laws, columns, members.size))
            else:
                self._launch("add_up")((-(-members.size // _THREADS), laws), (_THREADS,), (
                    self._laws, members, self._sets, self.sums, np.int64(records), count, np.int32(columns), set_count,
                ))
                self.visits[layout.numbers[number]] += self._passes
            self._launch("take")((columns,), (_THREADS,), (members, group.scales, self.effect, self._steps, count, np.int32(columns)))
            genotypes.there(group, self._steps, state)
        genotypes.settle(state, 0)
        self.reads += 1
