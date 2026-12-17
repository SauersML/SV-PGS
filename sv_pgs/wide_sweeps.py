"""The fit's sweeps on one card, whose genotypes stay there: ``piece_sweeps``' sweeps with a card's kernels (``card_sweep``), some pieces from far apart at once.

Only the laws' moments are in double. The residuals are carried in single precision, in units of r = W (z - X m - C g), so whoever takes a
solve's end from here forms the exact ones once and goes on from them where that matters (``full_data_fit._FullDataMeanField._exact_sweep``). The objective is not
summed anew after each sweep but moved by each block's exact change, which is known far better than the difference of two sums.
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import threading
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from sv_pgs.card_genotypes import CardGenotypes, Covariates, Group, People, far_apart
from sv_pgs.card_sampler import Layout
from sv_pgs.card_sweep import CardSweeps, Laws
from sv_pgs.device_plan import ShardedDualSource
from sv_pgs.device_sweep import MOMENTS, PANEL, PIECE_COLUMNS
from sv_pgs.dual_solve import BlockWork
from sv_pgs.host_kernels import launch
from sv_pgs.memory_broker import to_host
from sv_pgs.packed_genotypes import GROUP
from sv_pgs.piece_sweeps import _KL, _LEFT, _MEAN, _QUANTITIES, _SHIFT, _VARIANCE, _WHILE_JOINING, PIECE, Pieces, _begin_laws, _look, _shorten, ways_on

_BESIDE = 4
_PEOPLE_A_BLOCK = 5_000
"""The most blocks, far apart in the genome, that step from the same residuals, and how many people there have to be for each: unrelated records correlate by
chance the more, the fewer people there are. Four blocks in 20,000 people needed a tenth more passes than one."""

SINGLE = float(np.finfo(np.float32).eps)

WHOLE = 2.0**-21
"""The part of a step's peak, per code, of which r moves by whole numbers, and the part of r's own that its products take it in (``cuda/genotypes.cu``)."""


def _beside(people: int) -> int:
    return min(_BESIDE, max(1, people // _PEOPLE_A_BLOCK))


class CardCodes:
    """The members' genotypes in blocks, their ``pieces``, and the blocks' correlations, for the current card: the same for every order of the visits inside
    the pieces, whoever counts for a model and whatever it adjusts for. The genotypes themselves are the source's packed ones."""

    def __init__(self, cupy: Any, pieces: Pieces, group: np.ndarray, sign: np.ndarray, people: int) -> None:
        """``group`` and ``sign`` as ``device_sweep.SweepLayout`` takes them."""
        self.cupy, self._pieces, self._group, self._sign, self.people = cupy, pieces, group, sign, people
        # Blocks that step together lie side by side: the positions follow the groups, not the genome.
        self._groups = far_apart(sum(pieces.of_block), _beside(self.people))
        self._order = [number for group_blocks in self._groups for number in group_blocks]
        self.places = np.concatenate([np.arange(*pieces.bounds[number : number + 2]) for number in self._order])
        self.members = pieces.members[self.places]
        self.variants, self.signs, self.stands = group[self.members], sign[self.members], np.zeros(self.members.size, dtype=bool)
        self.stands[np.unique(self.variants, return_index=True)[1]] = True  # one member for each variant
        self._sweeps: CardSweeps | None = None
        self._covariates: weakref.WeakValueDictionary[bytes, Covariates] = weakref.WeakValueDictionary()

    def seated(self, source: Any, diseases: int) -> CardSweeps:
        """The sweeps over these codes, with room for ``diseases``."""
        sweeps = self._held(source)
        sweeps.seat(diseases)
        return sweeps

    def on_card(self, values: np.ndarray) -> Any:
        """Values [.][person] in single precision, 0 past the last person."""
        placed = self.cupy.zeros((values.shape[0], -(-self.people // GROUP) * GROUP), dtype=np.float32)
        placed[:, : self.people] = self.cupy.asarray(values)
        return placed

    def covariates(self, values: Any) -> Covariates:
        """A model's covariates [person][covariate] for its requests, on the card once for all models that have the same, as long as one of them holds them."""
        given = np.ascontiguousarray(to_host(values))
        key = hashlib.sha256(given).digest()
        held = self._covariates.get(key)
        if held is None:
            held = self._covariates[key] = Covariates(self.cupy, self.on_card(given.T))
        return held

    def weighted(self, source: Any, covariates: Sequence[Covariates], weights: np.ndarray) -> tuple[CardGenotypes, People]:
        """The genotypes, and people with each model's ``covariates`` and ``weights`` [model][person], and no residuals."""
        genotypes, on_card = self._held(source).genotypes, self.on_card(weights)
        return genotypes, People(self.cupy, covariates, on_card, on_card[:0], np.arange(0))

    def layouts(self, source: Any, covariates: Covariates, columns: int) -> list[Layout]:
        """The members for a sampler's ``columns``, in pieces of its own beside these ``covariates``, and once more with the borders in the middle of those."""
        store = source.source
        return [
            Layout(self.cupy, self.people, store.packed, store.means, store.scales, self._group, self._sign, covariates, columns, first, _beside(self.people)) for first in (PIECE, PIECE // 2)
        ]

    def tables(self, source: Any) -> Callable[[int], np.ndarray]:
        """What brings a piece's correlations to the host, in its members' own order: those that the sweeps go by, times the members' ``signs`` on both sides."""
        tables, place, widths = self._held(source).tables, np.argsort(self._order), np.diff(self._pieces.bounds)
        return lambda piece: _on_host(tables[place[piece]], widths[piece])

    def _held(self, source: Any) -> CardSweeps:
        if self._sweeps is None:
            self._sweeps = self._loaded(source)
        return self._sweeps

    def _loaded(self, source: Any) -> CardSweeps:
        cupy, store, pieces, lengths = self.cupy, source.source, self._pieces, np.diff(self._pieces.bounds)
        genotypes = CardGenotypes(cupy, self.people, store.packed, store.means, store.scales, PIECE * max(map(len, self._groups)), 1)
        genotypes.arrange([lengths[list(numbers)] for numbers in self._groups], self.variants, self.signs)
        # One value of either sign for each person, whose sums with the genotypes are exact in single precision.
        either = np.random.default_rng(0).choice([-1.0, 1.0], self.people)
        exact, expected = cupy.asarray(either), list[Any]()
        with contextlib.closing(source.blocks()) as tiles:
            for count, (start, _stop, tile) in zip(pieces.of_block, tiles, strict=True):
                for _piece in range(count):
                    own = pieces.members[slice(*pieces.bounds[len(expected) : len(expected) + 2])][:PANEL]
                    rows = cupy.asarray(self._group[own] - start)
                    few = (tile.codes_of(rows).astype(np.float64) - tile.means[rows][:, None]) * (cupy.asarray(self._sign[own]) / tile.scales[rows])[:, None]
                    expected.append(few @ exact)
        self._check(genotypes, self.on_card(either[None]), [expected[number] for number in self._order])
        return CardSweeps(cupy, genotypes, PIECE, 1)

    def _check(self, genotypes: CardGenotypes, column: Any, expected: Sequence[Any]) -> None:
        """The card's products of a ``column`` [1][person] with some of each block's first records are the ``expected`` ones, from their codes in double, but for half
        of single precision's digits of what a column of such a size has with a record by chance. If not, the kernels or the card are at fault."""
        cupy, off = self.cupy, list[Any]()
        nothing = Covariates(cupy, cupy.zeros_like(column))
        back = genotypes.reading(People(cupy, [nothing], cupy.ones_like(column), column, np.zeros(1)))
        for group in genotypes.groups:
            genotypes.open_group(group)
            found = back(group)[0]
            for block, start in zip(group.blocks, group.starts):
                own = expected[block.number]
                # A record without variation has no products in units of its scale.
                off.append(cupy.where(cupy.isfinite(own), cupy.abs(found[start : start + own.shape[0]] - own), 0.0).max())
        sizes = to_host(cupy.stack(off)) / np.sqrt(self.people)
        wrong = np.flatnonzero(~(sizes <= np.sqrt(SINGLE)))
        if wrong.size:
            raise RuntimeError(
                f"the card's products with the genotypes of block {wrong[0]} are off by {sizes[wrong[0]]:.3g} of their size. "
                "Its kernels or the card are at fault: run tests/test_card_genotypes_cuda.py there"
            )


def _on_host(table: Any, count: int) -> np.ndarray:
    """The correlations of a block's ``count`` records from its ``table`` on the card, whose whole rows come without a copy there."""
    return np.ascontiguousarray(to_host(table[:count])[:, :count])


_FIRST = threading.Lock()
"""Fits side by side ask for their codes at any time, and the first one's are for all."""


def card_codes(source: Any, pieces: Pieces, group: np.ndarray, sign: np.ndarray) -> CardCodes | None:
    """The codes in ``pieces`` on the card that ``source`` is on, or None on the host and for a source on several cards. All fits on these genotypes have the same,
    for as long as one of them holds them."""
    cupy = source.array_module
    if cupy is np or isinstance(source, ShardedDualSource):
        return None
    with _FIRST:
        held = source.kept().setdefault(CardCodes, weakref.WeakValueDictionary())
        codes = held.get(pieces.key)
        if codes is None:
            codes = held[pieces.key] = CardCodes(cupy, pieces, group, sign, source.sample_count)
        return codes


def card_tables(source: Any, wanted: Sequence[CardCodes]) -> BlockWork:
    """``CardCodes.tables`` of each of ``wanted``."""
    return BlockWork(answers=lambda: [codes.tables(source) for codes in wanted])


class _Images:
    """A d = (I - H) W^1/2 X d / sigma of several requests from one pass over ``codes``, for weights W [person] and H the projection on W^1/2 C, each with its
    own covariates C."""

    def __init__(self, source: Any, codes: CardCodes, columns: Sequence[int]) -> None:
        self._source, self.codes = source, codes
        self.genotypes = codes._held(source).genotypes
        self.genotypes.widen(max(columns))
        self._states: list[People] = []
        self._steps: list[Callable[[Group], Any]] = []
        self._over_roots: list[Any] = []

    def add(
        self, covariates: Covariates, weights: np.ndarray, columns: int, steps: Callable[[Callable[[], People], Any], Callable[[Group], Any]],
    ) -> None:
        """The next request, of so many ``columns``: its ``steps`` d [column][record] of an open group, made by what is given people with residuals of 0, where it
        asks for them, and W^1/2 [person]."""
        cupy, owner = self.codes.cupy, np.zeros(columns, dtype=np.int64)
        _genotypes, metric = self.codes.weighted(self._source, [covariates], weights[None])
        root = cupy.sqrt(metric.weights[0, : self.codes.people].astype(np.float64))
        self._over_roots.append(cupy.where(root > 0.0, 1.0 / root, 0.0))
        self._steps.append(steps(lambda: metric.beside(cupy, owner), root))
        self._states.append(metric.beside(cupy, owner))

    def made(self) -> list[Any]:
        """Every request's image [person][column], in double on the card."""
        self.genotypes.move_all(self._states, self._steps)
        cupy, people = self.codes.cupy, self.codes.people
        return [cupy.ascontiguousarray((-over * state.residuals[:, :people]).T) for over, state in zip(self._over_roots, self._states)]


def card_columns(
    source: Any, wanted: Sequence[tuple[CardCodes, Covariates, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> BlockWork:
    """[A diag(d) T U, A_S diag(e)] for each (codes, C, W, sigma^2, T [variant][.], d, U, S, e) (``band_solve.inverse_form``), from the first one's codes, in single
    precision's digits."""
    codes = wanted[0][0]

    def answers() -> list[Any]:
        cupy, place = codes.cupy, np.empty(source.variant_count, dtype=np.int64)
        place[codes.variants[codes.stands]] = np.flatnonzero(codes.stands)
        widths = [turn.shape[1] + strong.size for *_right, turn, strong, _sizes in wanted]
        images = _Images(source, codes, widths)

        def steps_of(noise: float, right: np.ndarray, weights: np.ndarray, turn: np.ndarray, strong: np.ndarray, sizes: np.ndarray) -> Callable[[Group], Any]:
            count, at, signs = turn.shape[1], place[strong], codes.signs / np.sqrt(noise)
            of_records, turned, own_sizes = cupy.asarray(np.where(codes.stands, signs * weights[codes.variants], 0.0)), cupy.asarray(turn), sizes * signs[at]

            def steps(group: Group) -> Any:
                here, made = slice(group.first, group.last), cupy.zeros((count + at.size, group.last - group.first))
                made[:count] = ((cupy.asarray(right[codes.variants[here]]) @ turned) * of_records[here, None]).T
                own = np.flatnonzero((at >= group.first) & (at < group.last))
                made[cupy.asarray(count + own), cupy.asarray(at[own] - group.first)] = cupy.asarray(own_sizes[own])
                return made

            return steps

        for width, (_codes, covariates, metric, *request) in zip(widths, wanted, strict=True):
            images.add(covariates, metric, width, lambda _people, _root: steps_of(*request))
        return images.made()

    return BlockWork(answers=answers)


def card_back_and_there(source: Any, wanted: Sequence[tuple[CardCodes, Covariates, np.ndarray, float, np.ndarray, Any]]) -> BlockWork:
    """A diag(d) A'P for each (codes, C, W, sigma^2, d [variant], P [person][column] on the card, free of the covariates in W's metric), back and there again in each
    group of the first one's codes that is opened, in single precision's digits."""
    codes = wanted[0][0]

    def answers() -> list[Any]:
        cupy, images = codes.cupy, _Images(source, codes, [given.shape[1] for *_metric, given in wanted])

        def steps_of(noise: float, weights: np.ndarray, given: Any, seated: Callable[[], People], root: Any) -> Callable[[Group], Any]:
            people = seated()
            people.residuals[:, : codes.people] = (root[:, None] * given).T
            # A record's sign is in both of its products.
            back, of_records = images.genotypes.reading(people), cupy.asarray(np.where(codes.stands, weights[codes.variants] / noise, 0.0))
            return lambda group: back(group) * of_records[group.first : group.last]

        for _codes, covariates, metric, *request in wanted:
            images.add(covariates, metric, request[-1].shape[1], lambda seated, root: steps_of(*request, seated, root))
        return images.made()

    return BlockWork(answers=answers)


def card_back(source: Any, wanted: Sequence[tuple[CardCodes, Covariates, np.ndarray, float, Any]]) -> BlockWork:
    """A'P [variant][column] on the host for each (codes, C, W, sigma^2, P [person][column] on the card, free of the covariates in W's metric), from the first one's
    codes, in single precision's digits."""
    codes = wanted[0][0]

    def answers() -> list[np.ndarray]:
        cupy, genotypes = codes.cupy, codes._held(source).genotypes
        genotypes.widen(max(given.shape[1] for *_metric, given in wanted))
        reads, found = list[Callable[[Group], Any]](), [np.zeros((source.variant_count, given.shape[1])) for *_metric, given in wanted]
        for _codes, covariates, weights, _noise, given in wanted:
            _genotypes, metric = codes.weighted(source, [covariates], weights[None])
            people = metric.beside(cupy, np.zeros(given.shape[1], dtype=np.int64))
            people.residuals[:, : codes.people] = (cupy.sqrt(metric.weights[0, : codes.people].astype(np.float64))[:, None] * given).T
            reads.append(genotypes.reading(people))
        for group in genotypes.groups:
            genotypes.open_group(group)
            here = slice(group.first, group.last)
            stands = codes.stands[here]
            variants, signs = codes.variants[here][stands], codes.signs[here][stands, None]
            for back, own, (_codes, _covariates, _weights, noise, _given) in zip(reads, found, wanted, strict=True):
                own[variants] = to_host(back(group)).T[stands] * signs / np.sqrt(noise)
        return found

    return BlockWork(answers=answers)


def card_squares(source: Any, wanted: Sequence[tuple[CardCodes, Covariates, np.ndarray, np.ndarray]]) -> BlockWork:
    """``dual_solve.column_squares`` of each (codes, covariates C, weights W, F with F F' = (C'WC)^+): every variant's x'Wx without the covariates' part, and its
    x'WCF, from the first one's codes, in single precision's digits."""
    codes = wanted[0][0]

    def answers() -> list[tuple[np.ndarray, np.ndarray]]:
        _codes, covariates, weights, factors = zip(*wanted)
        genotypes, state = codes.weighted(source, covariates, np.stack(weights))
        # The card's regressions are b = (C'WC)^+ C'Wx: x'WCF = b'(C'WC) F.
        ways = [gram[: own.count, : own.count] @ factor for gram, own, factor in zip(state.grams, covariates, factors, strict=True)]
        squares, regressions = np.empty((len(wanted), source.variant_count)), [np.empty((source.variant_count, way.shape[1])) for way in ways]
        for here, found, slopes in genotypes.squares(state):
            variants, own = codes.variants[here], to_host(slopes) * codes.signs[here, None, None]
            squares[:, variants] = to_host(found).T
            for number, (way, held) in enumerate(zip(ways, regressions, strict=True)):
                held[variants] = own[:, number, : way.shape[0]] @ way
        return list(zip(squares, regressions, strict=True))

    return BlockWork(answers=answers)


def card_spreads(source: Any, wanted: Sequence[tuple[CardCodes, Covariates, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> BlockWork:
    """Each person's variance of the linear predictor, 0 without a weight, for each (codes, C, W, F, the variants' variances, their x'WCF): over the
    effects and the covariates' coefficients, from the first one's codes, in single precision's digits."""
    codes = wanted[0][0]

    def answers() -> list[np.ndarray]:
        _codes, covariates, weights, factors, of_variants, regressions = zip(*wanted)
        genotypes, state = codes.weighted(source, covariates, np.stack(weights))

        def laws(here: slice) -> tuple[Any, Any]:
            variants, signs = codes.variants[here], codes.signs[here, None]
            variances = np.column_stack([np.where(codes.stands[here], variance[variants], 0.0) for variance in of_variants])
            slopes = np.zeros((variants.size, len(wanted), state.wide), dtype=np.float32)
            for number, (factor, held) in enumerate(zip(factors, regressions, strict=True)):
                slopes[:, number, : factor.shape[0]] = signs * (held[variants] @ factor.T)
            return codes.cupy.asarray(variances), codes.cupy.asarray(slopes)

        return list(to_host(genotypes.spread(state, laws))[:, : codes.people])

    return BlockWork(answers=answers)


@dataclass(frozen=True)
class Part:
    """Some models of a sweep, on the card: each one's covariates, people [model][person] in float32, records [position][model] in the codes' order, and on the
    host their log prior weights [model][class][node] and nodes [model][node]."""

    covariates: list[Covariates]
    weights: Any
    residuals: Any
    turns: Any
    squares: Any
    log_scale: Any
    mean: Any
    variance: Any
    shift: Any
    divergence: Any
    objective: Any
    noise: np.ndarray
    log_density: np.ndarray
    grid: np.ndarray


_RECORDS = {
    "turns": np.uint16, "squares": np.float64, "log_scale": np.float64, "mean": np.float64, "variance": np.float64, "shift": np.float64, "divergence": np.float32,
}
_LAW, _FOUND = ("squares", "log_scale", "mean", "shift"), ("variance", "third", "fourth")
"""What a law's moments are made from at the end of its sweeps, and those not known until then."""


def codes_bytes(people: int, records: int, pieces: int) -> int:
    """The card's bytes of what all models' sweeps share beside the genotypes, for ``records`` in so many ``pieces``: the tile of the pieces that are
    multiplied as one, their products with each other, every piece's correlations, and where each record's genotypes are and in which units."""
    width, short, half, single, double = PIECE * _beside(people), *(np.dtype(kind).itemsize for kind in (np.int16, np.float16, np.float32, np.float64))
    return width * people * half + width**2 * single + pieces * PIECE**2 * short + records * (6 * single + 3 * double)


def model_bytes(people: int, records: int, covariates: int) -> int:
    """The card's bytes of one model in sweeps ``_WHILE_JOINING``, with its moments at their end, its two columns in the products with the genotypes, and
    ``covariates`` that no other has."""
    half, single, double = (np.dtype(kind).itemsize for kind in (np.float16, np.float32, np.float64))
    laws = len(_WHILE_JOINING) * sum(np.dtype(kind).itemsize for kind in _RECORDS.values()) + len(_LAW + _FOUND) * double
    return laws * records + (2 * (len(_WHILE_JOINING) * single + half + single) + covariates * single) * people


def passing_bytes(records: int) -> int:
    """The host's bytes of a model's arrays on their way to its sweeps and back (``entering``, ``WideSweeps.moments``)."""
    return np.dtype(np.float64).itemsize * len(("squares", "log_scale", "mean", *MOMENTS)) * records


@functools.cache
def _sums(cupy: Any) -> tuple[Any, Any, Any]:
    """The sums over an axis of r^2 / w where w is positive, of |v w| and of 1 + (v w)^2, in double without an array between."""
    over = "a + b", "y = a", "0.0"
    return (
        cupy.ReductionKernel("float32 r, float32 w", "float64 y", "w > 0 ? (double)r * r / w : 0.0", *over, "sv_pgs_weighted_square"),
        cupy.ReductionKernel("float64 v, float64 w", "float64 y", "fabs(v * w)", *over, "sv_pgs_product_sum"),
        cupy.ReductionKernel("float64 v, float64 w", "float64 y", "1.0 + v * w * v * w", *over, "sv_pgs_size_square"),
    )


def entering(
    codes: CardCodes, turns: np.ndarray, covariates: Covariates, *, weights: np.ndarray, residuals: np.ndarray, squares: np.ndarray, log_scale: np.ndarray,
    mean: np.ndarray, noise: np.ndarray, log_density: np.ndarray, grid: np.ndarray,
) -> Part:
    """Models with the same ``covariates`` as they enter their first sweep, with one order's ``turns`` (``Pieces``): ``weights`` W and ``residuals`` W^1/2 (z - X m - C g) [model][person], the others [member][model].
    Their laws have no divergence yet, so after one sweep the objective is that of all of them."""
    cupy, shape = codes.cupy, (codes.members.shape[0], weights.shape[0])
    return Part(
        covariates=[covariates] * shape[1], weights=codes.on_card(weights), residuals=codes.on_card(residuals * np.sqrt(weights)),
        turns=cupy.repeat(cupy.asarray(turns[codes.places], dtype=np.uint16)[:, None], shape[1], axis=1), variance=cupy.zeros(shape), shift=cupy.zeros(shape),
        divergence=cupy.full(shape, np.nan, dtype=np.float32), objective=cupy.asarray(0.5 * np.einsum("ij,ij->i", residuals, residuals) / noise), noise=np.array(noise),
        log_density=log_density, grid=grid, **{name: cupy.asarray(np.ascontiguousarray(values[codes.members])) for name, values in (("squares", squares), ("log_scale", log_scale), ("mean", mean))},
    )


def _on_nodes(values: np.ndarray, nodes: int, past: float | None = None) -> np.ndarray:
    """A shorter lattice's nodes at the end filled with ``past``, or with its last node."""
    widths = [(0, 0)] * (values.ndim - 1) + [(0, nodes - values.shape[-1])]
    return np.pad(values, widths, mode="edge") if past is None else np.pad(values, widths, constant_values=past)


@dataclass(frozen=True)
class _Stand:
    """Where a model stands in one piece, on the host: what ``piece_sweeps``' kernels take of its prior, and its laws in double."""

    group: Group
    prior: tuple[Any, ...]
    laws: np.ndarray


class WideSweeps:
    """Sweeps of many models side by side, all their arrays on the card from one sweep to the next, as ``PanelSweeps`` keeps them."""

    def __init__(self, codes: CardCodes, class_index: np.ndarray, parts: Sequence[Part]) -> None:
        cupy, self.codes = codes.cupy, codes
        nodes = max(given.grid.shape[-1] for given in parts)
        self._log_density = np.concatenate([_on_nodes(given.log_density, nodes, -np.inf) for given in parts])
        self._grid = np.concatenate([_on_nodes(given.grid, nodes) for given in parts])
        self._noise = np.concatenate([given.noise for given in parts])
        self._classes = cupy.asarray(np.asarray(class_index, dtype=np.int32)[codes.members])
        records = {name: cupy.ascontiguousarray(cupy.concatenate([getattr(given, name) for given in parts], axis=1)) for name in _RECORDS}
        self._laws = Laws(
            classes=self._classes, density=cupy.asarray(np.exp(self._log_density), dtype=np.float32), node_exp=cupy.asarray(np.exp(self._grid), dtype=np.float32),
            noise=cupy.asarray(self._noise), settled=cupy.asarray(self._noise), **records,
        )
        self._objective = cupy.concatenate([given.objective for given in parts])
        self._covariates = [own for given in parts for own in given.covariates]
        self._weights, self._residuals = (cupy.concatenate([getattr(given, name) for given in parts]) for name in ("weights", "residuals"))
        self._people: People | None = None
        self._weighted_square, self._product_sum, self._size_square = _sums(cupy)

    @property
    def model_count(self) -> int:
        return self._noise.shape[0]

    def part(self, models: slice) -> Part:
        """``models`` as they stand, to go on beside others."""
        laws = {name: getattr(self._laws, name)[:, models] for name in _RECORDS}
        return Part(
            covariates=self._covariates[models], weights=self._weights[models], residuals=self._residuals[models], objective=self._objective[models],
            noise=self._noise[models], log_density=self._log_density[models], grid=self._grid[models], **laws,
        )

    def sweep(self, source: Any, noise: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One sweep of each model at its ``noise``: the residuals' squares (M), the ELBO pieces' totals (M, PIECE_COLUMNS), whose first makes the
        ELBO the objective carried here, and what rounding in single precision moves that objective by from one sweep to the next (M)."""
        cupy, laws = self.codes.cupy, self._laws
        sweeps = self.codes.seated(source, self.model_count)
        if self._people is None:
            self._people = People(cupy, self._covariates, self._weights, self._residuals, np.arange(self.model_count))
            sweeps.genotypes.begin(self._people)
        if not np.array_equal(noise, self._noise):
            # At other noise the same means and laws have another objective: the squares' part of it moves.
            moved = cupy.asarray(0.5 / noise - 0.5 / self._noise)
            self._objective += moved * (self._weighted_square(self._residuals, self._weights, axis=1) + self._product_sum(laws.squares, laws.variance, axis=0))
            laws.divergence += (moved * laws.squares * laws.variance).astype(np.float32)
            self._noise, laws.noise = np.array(noise), cupy.asarray(noise)
        sweeps.objective = self._objective
        sweeps.sweep(self._people, laws, 1, SINGLE)
        sweeps.genotypes.settle(self._people, 0)  # the step of the last block's move, which the next product would take first
        squares, variances = self._weighted_square(self._residuals, self._weights, axis=1), self._product_sum(laws.squares, laws.variance, axis=0)
        totals = np.empty((self.model_count, PIECE_COLUMNS))
        totals[:, 0] = to_host(self._objective - 0.5 * (squares + variances) / laws.noise)
        totals[:, 1] = to_host(variances)
        totals[:, 2] = np.abs(totals[:, 0])
        # Each law's part is rounded by itself: as the log of a sum near 1 and as its shift times its mean.
        return to_host(squares), totals, 2.0 * SINGLE * np.sqrt(to_host(self._size_square(laws.shift, laws.mean, axis=0)))

    def onward(self, model: int, tolerance: float) -> float:
        """``PieceSweeps.onward`` on a card. The looks are the host's own, at the pieces' tables here: only pieces with a law that has w_j v_j above 1 come to the
        host, their products with the residual formed anew."""
        cupy, people, sweeps = self.codes.cupy, self._people, self.codes._sweeps
        if people is None or sweeps is None:
            raise RuntimeError("a look beyond a sweep needs the sweep")
        wide = to_host(cupy.flatnonzero(self._laws.squares[:, model] * self._laws.variance[:, model] > self._noise[model]))
        if not wide.size:
            return 0.0
        blocks, tables = sweeps.genotypes.blocks, sweeps.tables
        numbers = np.unique(np.searchsorted([block.first for block in blocks], wide, side="right") - 1).tolist()
        alone, none = people.alone(model), np.zeros(0, dtype=np.int64)
        stands = [
            self._stand(model, alone, Group(cupy, [blocks[number]], blocks[number].means, blocks[number].scales, none, none, none)) for number in numbers
        ]
        steps = [np.zeros(stand.laws.shape[-1]) for stand in stands]

        def look(at: int) -> float:
            (_models, classes, squares, log_scale, log_density, grid, _counts, noise), laws = stands[at].prior, stands[at].laws[0]
            count = classes.shape[0]
            return _look(_on_host(tables[numbers[at]], count), np.ones(count), squares[0], classes, log_scale[0], log_density[0], grid[0], noise[0], laws, tolerance, steps[at])

        widths = np.array([own.shape[0] for own in steps])
        fell = sum((self._go(model, alone, stands[at], steps[at]) for at in ways_on(look, widths, tolerance)), 0.0)
        sweeps.genotypes.settle(people, 0)
        return fell

    def _products(self, alone: People, group: Group) -> np.ndarray:
        products = self.codes.cupy.empty(group.last - group.first)
        self.codes._sweeps.genotypes.back_directly(group, alone, products)
        return to_host(products)

    def _stand(self, model: int, alone: People, group: Group) -> _Stand:
        laws, here = self._laws, slice(group.first, group.last)
        nodes = 1 + int(np.flatnonzero(np.isfinite(self._log_density[model]).any(axis=0))[-1])
        log_density = np.ascontiguousarray(self._log_density[model : model + 1, :, :nodes])
        prior = (
            np.zeros(1, dtype=np.int64), to_host(self._classes[here]).astype(np.int64), *(to_host(values[here, model])[None] for values in (laws.squares, laws.log_scale)),
            log_density, np.ascontiguousarray(np.broadcast_to(self._grid[model, :nodes], log_density.shape)), np.array([nodes]), self._noise[model : model + 1],
        )
        held = np.zeros((1, _QUANTITIES, group.last - group.first))
        held[0, _MEAN], held[0, _SHIFT] = to_host(laws.mean[here, model]), to_host(laws.shift[here, model])
        launch(_begin_laws, *prior, held)
        held[0, _LEFT] = self._products(alone, group)
        return _Stand(group, prior, held)

    def _go(self, model: int, alone: People, stand: _Stand, steps: np.ndarray) -> float:
        """How much the objective falls as the piece goes its ``steps``, by its exact change; where it would rise the piece goes back."""
        cupy, laws, group, held, genotypes = self.codes.cupy, self._laws, stand.group, stand.laws, self.codes._sweeps.genotypes
        moved, scales = np.flatnonzero(steps), to_host(group.scales).astype(np.float64)
        # As the sweeps' own steps: whole parts of the largest, so that r and the means move by the same.
        shares = steps[moved] / scales[moved]
        unit = float(np.float32(np.abs(shares).max())) * WHOLE
        steps = np.zeros(steps.shape[0])
        steps[moved] = np.rint(shares / unit) * unit * scales[moved]
        products, first = self._products(alone, group), np.zeros(1, dtype=np.int64)
        after, squares, noise = held.copy(), stand.prior[2][0], float(self._noise[model])
        launch(_shorten, first, np.arange(steps.shape[0])[None], first, np.array([steps.shape[0]]), *stand.prior, held, steps[None], after)
        change = (after - held)[0]
        genotypes.there_directly(group, cupy.asarray(steps), alone)
        linear = np.sum(change[_KL] + 0.5 * squares / noise * change[_VARIANCE] - steps * products / noise)
        fell = -float(linear + 0.5 * float(alone.curvatures[0]) / noise)
        if not fell > 0.0:
            genotypes.there_directly(group, cupy.asarray(-steps), alone)
            return 0.0
        at, own = cupy.asarray(group.first + moved), after[0][:, moved]
        laws.mean[at, model] += cupy.asarray(steps[moved])
        laws.variance[at, model], laws.shift[at, model] = cupy.asarray(own[_VARIANCE]), cupy.asarray(own[_SHIFT])
        laws.divergence[at, model] = cupy.asarray(own[_KL] + 0.5 * squares[moved] / noise * own[_VARIANCE], dtype=np.float32)
        self._objective[model] -= fell
        return fell

    def residuals(self, models: slice = slice(None)) -> np.ndarray:
        """Each of ``models``' residual W^1/2 (z - X m - C g) as carried, (M, n) on the host."""
        weights, carried = (to_host(values[models])[:, : self.codes.people].astype(np.float64) for values in (self._weights, self._residuals))
        return np.divide(carried, np.sqrt(weights), out=np.zeros_like(carried), where=weights > 0.0)

    def moments(self, kernels: Any, models: slice = slice(None)) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Each of ``MOMENTS`` of ``models`` after the last sweep, (members, M) on the host, and their ELBO pieces' totals (M, PIECE_COLUMNS), from one
        evaluation of each law in double (``kernels``, a ``CudaPanelKernels``) at the shift and mean it ended with. The variances found so and those
        the sweep left agree to half single precision's digits, in their relative differences' root mean square over the records: most laws are
        exact to rounding, and one whose shift moved far since its walk is not. If not, a kernel or the card is at fault."""
        cupy, laws = self.codes.cupy, self._laws
        own = {name: cupy.ascontiguousarray(getattr(laws, name)[:, models]) for name in _LAW}
        count, wide = own["mean"].shape
        found = {name: cupy.empty((count, wide)) for name in _FOUND}
        log_density, noise, classes = cupy.asarray(self._log_density[models]), cupy.asarray(self._noise[models]), self._classes.astype(np.int64)
        grid = cupy.asarray(np.ascontiguousarray(np.broadcast_to(self._grid[models][:, None], log_density.shape)))
        base, conditional = (cupy.empty((PIECE, wide, grid.shape[-1])) for _array in range(2))
        pieces, totals, apart = cupy.empty((PIECE, wide, PIECE_COLUMNS)), cupy.zeros((wide, PIECE_COLUMNS)), cupy.zeros(wide)
        for first in range(0, count, PIECE):
            here = slice(first, min(first + PIECE, count))
            shared = {"first": 0, "width": here.stop - first, "conditional": conditional, "base": base, "squares": own["squares"][here], "noise": noise}
            kernels.node_terms(log_scale=own["log_scale"][here], classes=classes[here], log_density=log_density, grid=grid, **shared)
            kernels.node_moments(mean=own["mean"][here], shift=own["shift"][here], pieces=pieces, **{name: values[here] for name, values in found.items()}, **shared)
            totals += pieces[: here.stop - first].sum(axis=0)
            varies = own["squares"][here] > 0.0
            apart += cupy.sum(cupy.where(varies, laws.variance[here, models] / cupy.where(varies, found["variance"][here], 1.0) - 1.0, 0.0) ** 2, axis=0)
        off = np.sqrt(to_host(apart) / count)
        if np.any(off > np.sqrt(SINGLE)):  # false where they are not finite: the solve refuses those itself
            raise RuntimeError(
                f"the card's sweeps left variances that are not those of their laws (off by {np.nanmax(off):.3g} of their size). "
                "Its kernels or the card are at fault: run tests/test_wide_sweeps_cuda.py there"
            )
        moments = {}
        for name in MOMENTS:
            moments[name] = np.empty((count, wide))
            moments[name][self.codes.members] = to_host({**own, **found}[name])
        return moments, to_host(totals)
