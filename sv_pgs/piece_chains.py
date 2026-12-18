"""Samples from the posterior of the effects, by Gibbs sweeps over the pieces of ``piece_sweeps``.

A chain is a model of a ``Part``: it has its trait's law and its own noise, weights and overall size of the effects. At a piece one product with its genotypes
gives every chain its records' x_j'r. Then each chain goes through the piece's members several times and draws each effect from its law given all others, its node summed
over; the steps come off by the piece's table of correlations, less what the covariates explain of them (``_loads``): two records that follow the same ancestry aren't linked
beside it. In a table every person counts by their weight in the trait it belongs to, as they do in the residuals: by other links a chain's steps would not come off, and it can grow without end. So where a
yes/no trait's likelihood is written anew and its people count otherwise, the next read makes its table again. Traits in which all people count alike have one together. One product moves all residuals. So the residual is that of the effects as they
are held, and what the table rounds away is gone at the piece's next product. These products are most of a read, and in single precision: what that rounds in x_j'r is far below the spread that the
people's noise gives it.

After every pass linked members may trade places: the effects of two records, with their nodes, or their negatives where the correlation is negative. Without that a chain
leaves an effect at the record that found it first. Which pair is proposed depends on the correlations beside the covariates alone, and a trade undoes itself, so it
is taken by the ratio of the posterior's densities.

A record's effect on a yes/no trait is drawn from the likelihood that it has by itself (``yes_no_terms``), at a noise of 1. What it is written about moves with the chains (``write_about``)."""
from __future__ import annotations

import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import fields, replace
from functools import cached_property
from itertools import zip_longest
from typing import Any, NamedTuple

import numba
import numpy as np

from sv_pgs.compiled import compiled
from sv_pgs.covariates import Adjusted
from sv_pgs.dual_solve import BlockWork, looking
from sv_pgs.host_kernels import _exponentials, launch
from sv_pgs.fit_journal import midway
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.piece_sweeps import _BY_MODEL, _MEAN, _QUANTITIES, _UNIT, PIECE, Part, PieceSweeps, _add_row, _Genotypes, _largest, _nodes, _Tables, shares_of
from sv_pgs.progress import timing
from sv_pgs.shared_crosses import all_or_nothing
from sv_pgs.shared_rows import SharedRows
from sv_pgs.yes_no_terms import (
    BEYOND, CURVE, NARROW, Asked, Reference, Terms, _end, _gain, _heights, _law_at, _leaning, _peak, _points, _together, _wide_masses, in_units, terms_of,
)

SUMS = ("mean", "square of the mean", "variance", "shift")
"""What the sums of a set are over its chains' passes over a member: of the conditional law's mean, its square, the variance and the shift h."""

LINKED = 0.3
"""Members with a correlation above this, beside the covariates, may trade places."""

NO_EFFECT = float(np.log(np.finfo(np.float64).tiny))
"""The log variance of a record without an effect. Its draws are 0 in the chains' single precision, and no other record trades effects with it."""

_WORD = np.iinfo(np.uint64).bits
"""A member's partners are bits, so many to a word (``links``)."""

_LANES = 8
"""The single-precision numbers that a processor takes at once: a member's nodes are filled up to whole ones."""

_TERMS = ("level", "loss", "share", "root")
"""What a member's laws take of each node, in single precision: the ``share`` of 1 / omega that is its variance once it is seen (``piece_sweeps._nodes``), the ``loss``
1 - share, less the member's least, and its weight at a shift of 0 as the ``root`` times the exponential of the ``level``, which counts from the member's largest."""

_KINDS = len(_TERMS)

_LEAST = np.sqrt(np.finfo(np.float32).tiny)
"""A precision below this adds nothing to a node's own, so it counts as this one, and the shares stay numbers of single precision."""


@compiled(nogil=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _weigh(half, level, loss, share, root, weights, powers):
    """The nodes' ``weights`` at a shift whose h^2 / (2 omega) is ``half``, their sum, and the mean and the variance of their shares. With the losses in the exponent, which are small where
    the shift is large, nothing large cancels. They count from the least: a record that a trait's people don't have is all losses of 1, and what rounding leaves of its h^2 / omega has
    no bound."""
    for node in range(level.shape[0]):
        weights[node] = level[node] - half * loss[node]
    peak = _largest(weights)
    for node in range(level.shape[0]):
        weights[node] -= peak
    _exponentials(weights, powers)
    total = centre = spread = np.float32(0.0)
    for node in range(level.shape[0]):
        weights[node] *= root[node]
        total += weights[node]
        centre += weights[node] * share[node]
    middle = centre / total
    for node in range(level.shape[0]):
        away = share[node] - middle
        spread += weights[node] * away * away
    return np.float64(total), np.float64(middle), np.float64(spread / total)


@compiled(nogil=True)
def _drawn_node(weights, uniform):
    """A node by its weight: first which of the ``_LANES`` lanes, whose sums a processor makes at once, then which of its nodes. One whose weight rounding hides in the sum has none and is never drawn: it can
    be a place behind the law's own nodes, or the outermost point of a line. The last of the others takes what rounding leaves over."""
    a = b = c = d = e = f = g = h = np.float32(0.0)
    for at in range(0, weights.shape[0], _LANES):
        a += weights[at]
        b += weights[at + 1]
        c += weights[at + 2]
        d += weights[at + 3]
        e += weights[at + 4]
        f += weights[at + 5]
        g += weights[at + 6]
        h += weights[at + 7]
    lanes = (np.float64(a), np.float64(b), np.float64(c), np.float64(d), np.float64(e), np.float64(f), np.float64(g), np.float64(h))
    total = 0.0
    for own in lanes:
        total += own
    target, reached, left, lane = uniform * total, 0.0, 0.0, 0
    for one in range(_LANES):
        if total + lanes[one] > total:
            lane, left = one, target - reached
            reached += lanes[one]
            if reached > target:
                break
    node, whole, within = lane, np.float32(lanes[lane]), np.float32(0.0)
    for at in range(lane, weights.shape[0], _LANES):
        if whole + weights[at] > whole:
            node = at
            within += weights[at]
            if within > left:
                break
    return node


class Law(NamedTuple):
    """What a trait's effects are drawn from, its members in the fit's own order. A member has the log variance ``log_scale`` [members] + ``grid`` [classes, nodes] with
    the log weight ``log_density`` [classes, nodes]. With ``acting`` [members], each one's chance to act, a node's weight is times that chance where the node ``acts`` [nodes],
    and times 1 less it elsewhere. ``rates`` and ``stretches`` [numbers, nodes]: how a node's log weight and log variance change with each of the numbers that the law is made
    of. The chains then sum the log evidence's slope in each, a part from every member; the loop knows nothing else of them."""

    log_density: np.ndarray
    grid: np.ndarray
    log_scale: np.ndarray
    acting: np.ndarray | None = None
    acts: np.ndarray | None = None
    rates: np.ndarray | None = None
    stretches: np.ndarray | None = None


class _Laws(NamedTuple):
    """All traits' laws beside each other as the loop takes them, those of the members of one piece: [trait, ...], ``counts`` the nodes that are a trait's own."""

    log_density: np.ndarray
    grid: np.ndarray
    acts: np.ndarray
    rates: np.ndarray
    stretches: np.ndarray
    counts: np.ndarray
    classes: np.ndarray
    log_scale: np.ndarray
    acting: np.ndarray


_OWN = tuple(name for name in Terms._fields if name != "square")
"""What a yes/no trait's member has beside its square."""

_UNITS = ("an effect of 1", "a product of 1 with the residual", "the likelihood's peak")
"""What is told in a yes/no trait's member's own units: how large each is there."""

_NOTHING = np.float32(np.log(np.finfo(np.float32).eps))
"""The log of a share that rounding in single precision hides."""


class _Own(NamedTuple):
    """What the visits to a yes/no trait's records need and all its chains share, for the members of one piece; ``which`` [traits] is a trait's row in the others, -1 for a measured one. All is as for a chain with
    the ``largest`` [rows] of their overall sizes. In units that are smaller by the root of what another chain's size is less, the same law and the same points are its own.

    ``curve`` [rows, ``CURVE``, members], and in ``units`` [rows, ``_UNITS``, members] how many units an effect of 1 is, how many a product of 1 with the residual moves it, and where the likelihood has its peak. ``law`` [rows,
    members, 2, nodes]: the log weights and the variances of the nodes, and in ``close`` those of the narrow ones, in single precision and filled up to whole lanes. The others are summed over points, and ``whole`` [rows,
    members] is the log of all their mass. The ``line`` has each row's points, one row's after the other's, with no effect in the ``middle`` [rows]. A member has as many of them to each side as it needs, in whole blocks of
    lanes: from ``starts`` [rows, members + 1] on, up to the next member's, are its ``mass`` at these and its ``slopes`` [numbers, points of all members]."""

    which: np.ndarray
    largest: np.ndarray
    curve: np.ndarray
    units: np.ndarray
    law: np.ndarray
    close: np.ndarray
    whole: np.ndarray
    line: np.ndarray
    middle: np.ndarray
    starts: np.ndarray
    mass: np.ndarray
    slopes: np.ndarray


def all_measured(traits: int, members: int) -> _Own:
    """That none of the ``traits`` is a yes/no one."""
    return _own_of(np.full(traits, -1, dtype=np.int64), np.empty(0), np.empty((0, len(CURVE), members)), np.empty((0, len(_UNITS), members)), 0)


def _own_of(which: np.ndarray, largest: np.ndarray, curve: np.ndarray, units: np.ndarray, nodes: int) -> _Own:
    """``_Own`` without points yet, its laws of so many ``nodes`` still to be filled in."""
    rows, members, single = largest.shape[0], curve.shape[2], np.float32
    return _Own(
        which, largest, curve, units, np.empty((rows, members, 2, nodes)), np.empty((rows, members, 2, -(-nodes // _LANES) * _LANES), dtype=single), np.empty((rows, members), dtype=single),
        np.empty(0, dtype=single), np.empty(rows, dtype=np.int64), np.zeros((rows, members + 1), dtype=np.int64), np.empty(0, dtype=single), np.empty((0, 0), dtype=single),
    )


@compiled(parallel=True, nogil=True, error_model="numpy")
def _own_units(terms, squares, curve, units):
    """``curve`` and ``units`` (``_Own``) of members with the ``terms`` [rows, ``_OWN``, members] and ``squares`` [rows, members]."""
    members = terms.shape[2]
    for one in numba.prange(terms.shape[0] * members):
        row, j = np.int64(one) // members, np.int64(one) % members
        in_units(terms[row, :, j : j + 1], curve[row, :, j : j + 1])
        size = np.sqrt(max(squares[row, j], _LEAST) / curve[row, 3, j])
        units[row, 0, j], units[row, 1, j] = size, size / squares[row, j] if squares[row, j] > 0.0 else 0.0
        units[row, 2, j] = _peak(curve[row, 0, j], curve[row, 1, j], curve[row, 2, j], curve[row, 3, j])


@compiled(parallel=True, nogil=True, error_model="numpy")
def _own_reach(products, record, signs, rows, less, squares, effect, curve, units, gains, reach):
    """For each chain of a yes/no trait: how much each member's likelihood can win [chains, members], and how far from no effect any has its peak, beside what the others are now or without them."""
    for one in numba.prange(rows.shape[0]):
        k = np.int64(one)
        row, far = rows[k], 0.0
        for j in range(record.shape[0]):
            gains[k, j] = 0.0
            if row >= 0 and squares[row, j] > 0.0:
                pull, bend, share, square = curve[row, :, j]
                size, per, peak = units[row, :, j]
                shift = pull / square - signs[j] * products[record[j], k] * per - np.float64(effect[k, j]) * size
                for start in (0.0, shift):
                    gains[k, j], far = max(gains[k, j], _gain(start, peak, pull, bend, share, square)), max(far, abs(peak - start))
        reach[k] = (far + BEYOND) / less[k]


@compiled(parallel=True, nogil=True, error_model="numpy")
def _own_laws(laws, traits, largest, units, gains, own_law, own_close, own_whole, ends):
    """``law``, ``close`` and ``whole`` of an ``_Own`` whose rows are these ``traits``, and how far out each member's effects can be [rows, members]. Numba leaves out what is written to an array it finds in a tuple, so
    each has its own name here."""
    members = ends.shape[1]
    for one in numba.prange(ends.shape[0] * members):
        row, j = np.int64(one) // members, np.int64(one) % members
        t = traits[row]
        of, size, widest, whole = laws.classes[t, j], units[row, 0, j], 0.0, 0.0
        acting, resting = np.log(laws.acting[t, j]), np.log1p(-laws.acting[t, j])
        law, close = own_law[row, j], own_close[row, j]
        close[0], close[1] = -np.inf, 0.0
        for m in range(laws.counts[t]):
            law[0, m] = _worth(laws.log_density[t, of], laws.acts[t], acting, resting, m)
            law[1, m] = np.exp(laws.log_scale[t, j] + largest[row] + laws.grid[t, of, m]) * size * size
            if law[1, m] <= NARROW:
                close[0, m], close[1, m] = law[0, m], law[1, m]
            else:
                widest, whole = max(widest, law[1, m]), whole + np.exp(law[0, m])
        own_whole[row, j], ends[row, j] = np.log(whole), _end(gains[row, j], widest)


@compiled(parallel=True, nogil=True, error_model="numpy")
def _own_masses(laws, traits, own, lot, halves, far, apart, mass, slopes):
    """``mass`` and ``slopes`` of ``own`` for the rows of a ``lot``, each under its own name, as in ``_own_laws``. A member has mass at its first points on either side of no effect, ``halves`` [rows, members] many. The
    rows' points are so ``far`` out and so far ``apart``, in double precision and laid out as the ``line``."""
    members = halves.shape[1]
    for one in numba.prange(lot.shape[0] * members):
        row, j = lot[np.int64(one) // members], np.int64(one) % members
        t, start, end, from_here = traits[row], own.starts[row, j], own.starts[row, j + 1], own.middle[row]
        mass[start:end] = -np.inf
        if end > start:
            half, middle, count = halves[row, j], (start + end) // 2, laws.counts[t]
            here = slice(middle - half, middle + half + 1)
            _wide_masses(
                far[from_here:], apart[from_here:], half, own.law[row, j, 0, :count], own.law[row, j, 1, :count], laws.rates[t], laws.stretches[t], mass[here], slopes[:, here],
            )


def shared_by_chains(terms, squares, laws, owner, sizes, products, record, signs, effect) -> Iterator[tuple[np.ndarray, _Own]]:
    """All chains in lots, the numbers of each lot's with the ``_Own`` they need, before any of them moves. ``terms`` {trait: [``_OWN``, members]} are those of the yes/no traits, by the place of a trait's law in
    ``laws``. A member has the more points the further a chain stands from where its likelihood has the peak. So a lot has as many of the traits as there is memory for, at least one, whose points are its own: which
    ones move together changes no draw. A lot's arrays have to be let go before the next is asked for."""
    if not terms:
        yield np.arange(owner.size), all_measured(laws.counts.shape[0], record.shape[0])
        return
    traits, rows, members = np.array(sorted(terms), dtype=np.int64), np.full(laws.counts.shape[0], -1, dtype=np.int64), record.shape[0]
    rows[traits] = np.arange(traits.size)
    row, numbers, broker = rows[owner], laws.rates.shape[1], current_broker()
    largest = np.full(traits.size, -np.inf)
    np.maximum.at(largest, row[row >= 0], sizes[row >= 0])
    less = np.exp(0.5 * (sizes - np.where(row >= 0, largest[row], sizes)))
    curve, units, square = np.empty((traits.size, len(CURVE), members)), np.empty((traits.size, len(_UNITS), members)), np.stack([squares[np.argmax(row == own)] for own in range(traits.size)])
    launch(_own_units, np.stack([terms[trait] for trait in traits.tolist()]), square, curve, units)
    gains, reach, ends = np.empty((owner.size, members)), np.empty(owner.size), np.empty((traits.size, members))
    launch(_own_reach, products, record, signs, row, less, square, effect, curve, units, gains, reach)
    own = _own_of(rows, largest, curve, units, int(laws.counts[traits].max()))
    launch(_own_laws, laws, traits, largest, units, np.stack([gains[row == one].max(axis=0) for one in range(traits.size)]), own.law, own.close, own.whole, ends)
    points = [_points(float(reach[row == one].max()), float(ends[one].max())) for one in range(traits.size)]
    halves = np.stack([np.minimum(np.searchsorted(far, out), far.size - 1) for (far, _apart), out in zip(points, ends)])
    middles = np.array([-(-far.size // _LANES) * _LANES for far, _apart in points])
    outwards = [np.pad(far, (0, middle - far.size), mode="edge") for (far, _apart), middle in zip(points, middles)]
    line = np.concatenate([way for far in outwards for way in (-far[-1:], -far[:0:-1], far)])
    apart = np.concatenate([np.pad(way, (middle, middle - way.size)) for (_far, way), middle in zip(points, middles)])
    counts = np.where(own.whole > -np.inf, 2 * _LANES * (halves // _LANES + 1), 0)
    of_row, longest, chains = counts.sum(axis=1), counts.max(axis=1), np.bincount(row[row >= 0], minlength=traits.size)
    own = own._replace(line=line.astype(np.float32), middle=2 * np.cumsum(middles) - middles)
    # A processor holds what its chain has seen of its members' points and, for one member at a time, what ``_weigh_own`` fills.
    standing, single, first = sum(part.nbytes for part in own) + gains.nbytes + line.nbytes + apart.nbytes, np.dtype(np.float32).itemsize, 0
    while first < traits.size:
        together, on_processor = np.cumsum(of_row[first:]), np.maximum.accumulate((numbers > 0) * of_row[first:] + len(("wide", "lines", "powers", "exponents")) * longest[first:])
        needed = standing + single * ((1 + numbers) * together + np.minimum(np.cumsum(chains[first:]), numba.get_num_threads()) * on_processor)
        count = traits.size - first if broker is None else max(int(np.searchsorted(needed, broker.reclaimable(HOST), side="right")), 1)
        lot, total = np.arange(first, first + count), int(together[count - 1])
        starts = np.zeros((traits.size, members + 1), dtype=np.int64)
        starts[lot, 1:] = np.cumsum(counts[lot]).reshape(count, members)
        starts[lot, 0] = together[:count] - of_row[lot]
        reason = f"the points at which a piece's effects on yes/no traits are weighed, up to {int(longest[lot].max())} a record"
        with nullcontext() if broker is None else broker.reserve(HOST, int(needed[count - 1]), reason):
            filled = own._replace(starts=starts, mass=np.empty(total, dtype=np.float32), slopes=np.zeros((numbers, total), dtype=np.float32))
            launch(_own_masses, laws, traits, filled, lot, halves, line, apart, filled.mass, filled.slopes)
            yield np.flatnonzero((row >= first) & (row < first + count) | (row < 0) & (first == 0)), filled
            del filled
        first += count


def laid(laws: Sequence[Law], numbers: int = 0) -> tuple[np.ndarray, ...]:
    """The fields of ``_Laws`` that all pieces share. A shorter lattice ends in zeros, which the loop doesn't read."""
    counts, shape = np.array([law.grid.shape[1] for law in laws], dtype=np.int64), (len(laws), max(law.grid.shape[0] for law in laws))
    nodes = int(counts.max())
    log_density, grid, acts = np.zeros((*shape, nodes)), np.zeros((*shape, nodes)), np.ones((len(laws), nodes), dtype=np.bool_)
    rates, stretches = np.zeros((len(laws), numbers, nodes)), np.zeros((len(laws), numbers, nodes))
    for trait, law in enumerate(laws):
        own = slice(int(counts[trait]))
        log_density[trait, : law.grid.shape[0], own], grid[trait, : law.grid.shape[0], own] = law.log_density, law.grid
        if (law.acting is None) != (law.acts is None):
            raise ValueError("a law with chances to act needs the nodes that do, and the other way round")
        if law.acts is not None:
            acts[trait, own] = law.acts
        if numbers:
            rates[trait][:, own], stretches[trait][:, own] = law.rates, law.stretches
    return log_density, grid, acts, rates, stretches, counts


@compiled(nogil=True, error_model="numpy")
def _lay_out(squares, log_scale, classes, log_density, grid, acts, acting, resting, count, noise, terms, least):
    """``terms`` [members, ``_TERMS``, nodes] at a noise, and the ``least`` loss of each member. Those behind the ``count`` nodes of the law have no weight."""
    scratch = np.empty((5, count))
    level, share, root, small = scratch[0], scratch[1], scratch[2], scratch[3]
    for j in range(squares.shape[0]):
        own, of = terms[j], classes[j]
        _nodes(max(squares[j] / noise, _LEAST), log_scale[j], log_density[of, :count], grid[of, :count], scratch)
        for node in range(count):
            level[node] += acting[j] if acts[node] else resting[j]
            small[node] = 1.0 - share[node] if share[node] < 0.5 else small[node] * share[node]
        top, least[j] = _largest(level), np.min(small)
        for node in range(count):
            own[0, node] = level[node] - top
            own[1, node] = small[node] - least[j]
            own[2, node], own[3, node] = share[node], root[node]
        own[0, count:], own[1, count:], own[2, count:], own[3, count:] = -np.inf, 1.0, 0.0, 0.0


@compiled(nogil=True, fastmath={"reassoc", "contract"})
def _along(load, way):
    """What the covariates explain of a member's correlation with all steps so far. ``way`` has the lanes of the trait's own covariates, and ``load`` as many as any trait's: how
    many are added up decides the order."""
    found = np.float32(0.0)
    for c in range(way.shape[0]):
        found += load[c] * way[c]
    return np.float64(found)


@compiled(nogil=True)
def _pull(j, k, products, record, signs, root, load, moved, way):
    """x_j'r of a member after the steps so far."""
    return signs[j] * products[record[j], k] - root[j] * (np.float64(moved[j]) - _along(load[j], way))


@compiled(nogil=True)
def _step(j, step, root, table, load, moved, way):
    """A member's effect has gone a ``step``: ``moved`` has all members' correlations with the steps, and ``way`` the covariates'."""
    size = root[j] * step
    _add_row(np.float32(size * _UNIT), table[j], moved)
    for c in range(way.shape[0]):
        way[c] += np.float32(size) * load[j, c]


@compiled(nogil=True)
def _worth(log_density, acts, acting, resting, node):
    return log_density[node] + (acting if acts[node] else resting)


@compiled(nogil=True)
def _ones(word):
    """How many bits of a ``word`` are set: of every two, of every four and of every byte side by side; the product adds up the bytes (Warren, Hacker's Delight, section 5-1)."""
    word = word - ((word >> np.uint64(1)) & np.uint64(0x5555555555555555))
    word = (word & np.uint64(0x3333333333333333)) + ((word >> np.uint64(2)) & np.uint64(0x3333333333333333))
    word = (word + (word >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int64((word * np.uint64(0x0101010101010101)) >> np.uint64(56))


@compiled(nogil=True)
def _partner_count(own):
    """How many partners a member has whose row of ``links`` is ``own``."""
    found = 0
    for at in range(own.shape[0]):
        found += _ones(own[at])
    return found


@compiled(nogil=True)
def _partner(own, number):
    """The place of its partner ``number``, counted from 0 in rising order."""
    at, here = 0, _ones(own[0])
    while number >= here:
        number, at = number - here, at + 1
        here = _ones(own[at])
    word = own[at]
    for _before in range(number):
        word &= word - np.uint64(1)  # takes the lowest one away
    return at * _WORD + _ones((word & (~word + np.uint64(1))) - np.uint64(1))


@compiled(nogil=True, error_model="numpy")
def _trade(
    products, k, record, signs, table, load, linked, partners, classes, squares, log_scale, log_density, grid, acts, acting, resting, noise, root, effect, node, moved, way,
):
    """As many proposals as members have a partner: two linked ones trade their effects and nodes. Each takes the same random numbers whatever comes of it, so the draws that follow don't hang on records without an
    effect."""
    for _proposal in range(linked.shape[0]):
        j = linked[np.random.randint(linked.shape[0])]
        i, uniform = _partner(partners[j], np.random.randint(_partner_count(partners[j]))), np.random.random()
        link = root[i] * root[j] * (table[j, i] * _UNIT - _along(load[j], load[i, : way.shape[0]]))
        sign = 1.0 if link > 0.0 else -1.0
        held_j, held_i, a, b = np.float64(effect[j]), np.float64(effect[i]), node[j], node[i]
        step_j, step_i = sign * held_i - held_j, sign * held_j - held_i
        at_j, at_i = _pull(j, k, products, record, signs, root, load, moved, way), _pull(i, k, products, record, signs, root, load, moved, way)
        change = (step_j * at_j + step_i * at_i - 0.5 * (step_j * step_j * squares[j] + step_i * step_i * squares[i]) - step_i * step_j * link) / noise
        of_j, of_i = classes[j], classes[i]
        j_a, j_b = log_scale[j] + grid[of_j, a], log_scale[j] + grid[of_j, b]
        i_a, i_b = log_scale[i] + grid[of_i, a], log_scale[i] + grid[of_i, b]
        change += _worth(log_density[of_j], acts, acting[j], resting[j], b) + _worth(log_density[of_i], acts, acting[i], resting[i], a)
        change -= _worth(log_density[of_j], acts, acting[j], resting[j], a) + _worth(log_density[of_i], acts, acting[i], resting[i], b)
        change -= 0.5 * (j_b + i_a - j_a - i_b)
        change -= 0.5 * (held_i * held_i * (np.exp(-j_b) - np.exp(-i_b)) + held_j * held_j * (np.exp(-i_a) - np.exp(-j_a)))
        if change >= 0.0 or uniform < np.exp(change):
            effect[j], effect[i], node[j], node[i] = sign * held_i, sign * held_j, b, a
            _step(j, step_j, root, table, load, moved, way)
            _step(i, step_i, root, table, load, moved, way)


@compiled(nogil=True, fastmath={"contract"})
def _count_in(weights, often, pull, seen):
    """seen[0] += weights often, and seen[1] += weights pull."""
    for node in range(weights.shape[0]):
        seen[0, node] += weights[node] * often
        seen[1, node] += weights[node] * pull


@compiled(nogil=True, fastmath={"reassoc", "contract"})
def _slope(rates, stretches, least, loss, share, seen):
    """The sum over a law's nodes of what a visit has ``seen`` of them, each node's weight and its weight times h^2 / omega, times the slope of the node's own evidence. The
    evidence of variance v is -log(1 + v omega) / 2 + h^2 / omega share / 2, whose slope in log v is share (loss h^2 / omega - 1) / 2."""
    found = 0.0
    for node in range(rates.shape[0]):
        often = np.float64(seen[0, node])
        found += rates[node] * often + 0.5 * stretches[node] * np.float64(share[node]) * ((least + np.float64(loss[node])) * np.float64(seen[1, node]) - often)
    return found


@compiled(nogil=True, error_model="numpy", fastmath={"contract"})
def _massed(heights, mass, base):
    """The log likelihood at some points, against that of no effect, becomes the log weight of these; the largest."""
    for p in range(heights.shape[0]):
        heights[p] += mass[p] - base
    return _largest(heights)


@compiled(nogil=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _weigh_own(line, mass, whole, close, curve, peak, shift, tight, centre, narrow, wide, lines, powers, exponents):
    """The weights of a yes/no trait's ``narrow`` nodes and of its points on the ``line`` in ``wide``, the sums of both, which points have any, and the effect's mean and variance, in its unit. It has the mean ``centre`` and the variance
    ``tight`` times its own under a narrow node.

    The points are taken in blocks, from no effect and the likelihood's peak outwards. Beyond both the likelihood only falls: where it, times all of the law's mass, is ``_NOTHING`` beside the largest weight, no point
    further out counts."""
    pull, bend, share, square = curve
    one, half, middle, base = np.float32(1.0), np.float32(0.5), line.shape[0] // 2, np.float32(0.0)
    slope, curvature = _leaning(shift, bend, share, square)
    steep, bent = np.float32(pull - slope), np.float32(curvature)
    for node in range(narrow.shape[0]):
        tight[node] = one / (one + close[1, node] * bent)
        centre[node] = close[1, node] * tight[node] * steep
        narrow[node] = close[0, node] + half * steep * centre[node]
    most, first, last = _largest(narrow), middle, middle
    if middle:
        end = line.shape[0]
        place = np.searchsorted(line[middle:], np.float32(abs(peak - shift)))
        place = min(max(middle + place if peak > shift else middle - place, 0), end - 1) // _LANES * _LANES
        first, last = min(place, middle - _LANES), max(place, middle) + _LANES
        a, b, c, d, e = np.float32(shift), np.float32(pull), np.float32(bend), np.float32(share), np.float32(square)
        _heights(line[first:last], a, b, c, d, e, wide[first:last], lines, powers, exponents)
        base = wide[middle]
        low, high = wide[first] - base, wide[last - 1] - base
        most = max(most, _massed(wide[first:last], mass[first:last], base))
        while last < end and high + whole > most + _NOTHING:
            _heights(line[last : last + _LANES], a, b, c, d, e, wide[last : last + _LANES], lines, powers, exponents)
            high = wide[last + _LANES - 1] - base
            most = max(most, _massed(wide[last : last + _LANES], mass[last : last + _LANES], base))
            last += _LANES
        while first > 0 and low + whole > most + _NOTHING:
            _heights(line[first - _LANES : first], a, b, c, d, e, wide[first - _LANES : first], lines, powers, exponents)
            low = wide[first - _LANES] - base
            most = max(most, _massed(wide[first - _LANES : first], mass[first - _LANES : first], base))
            first -= _LANES
    for node in range(narrow.shape[0]):
        narrow[node] -= most
    _exponentials(narrow, powers)
    of_narrow = of_wide = middle_narrow = middle_wide = spread = np.float32(0.0)
    for node in range(narrow.shape[0]):
        narrow[node] *= np.sqrt(tight[node])
        of_narrow += narrow[node]
        middle_narrow += narrow[node] * centre[node]
    for p in range(first, last):
        wide[p] -= most
    _exponentials(wide[first:last], powers)
    for p in range(first, last):
        of_wide += wide[p]
        middle_wide += wide[p] * line[p]
    total = of_narrow + of_wide
    mean = (middle_narrow + middle_wide) / total
    for node in range(narrow.shape[0]):
        away = centre[node] - mean
        spread += narrow[node] * (away * away + close[1, node] * tight[node])
    for p in range(first, last):
        away = line[p] - mean
        spread += wide[p] * away * away
    return np.float64(of_narrow), np.float64(of_wide), first, last, np.float64(mean), np.float64(spread / total), steep


@compiled(nogil=True, fastmath={"contract"})
def _count_own(narrow, wide, often, tight, centre, steep, seen, seen_wide):
    """seen[0] and ``seen_wide`` += the weights, and seen[1] += those of the narrow nodes times the slope of each one's own evidence in its log variance."""
    one, half = np.float32(1.0), np.float32(0.5)
    for node in range(narrow.shape[0]):
        seen[0, node] += narrow[node] * often
        seen[1, node] += narrow[node] * often * half * (tight[node] * (one + steep * centre[node]) - one)
    for p in range(wide.shape[0]):
        seen_wide[p] += wide[p] * often


@compiled(nogil=True, error_model="numpy")
def _trade_own(products, k, record, signs, table, load, linked, partners, curve, law, root, size, per, effect, node, moved, way):
    """``_trade`` for a yes/no trait. The densities are those of the effects under their narrow nodes, or under all wide ones together. An effect of a node that is narrow for one of the two records and
    not for the other stays where it is."""
    for _proposal in range(linked.shape[0]):
        j = linked[np.random.randint(linked.shape[0])]
        i, uniform = _partner(partners[j], np.random.randint(_partner_count(partners[j]))), np.random.random()
        a, b = node[j], node[i]
        if (a >= 0 and law[i, 1, a] > NARROW) or (b >= 0 and law[j, 1, b] > NARROW):
            continue
        link = root[i] * root[j] * (table[j, i] * _UNIT - _along(load[j], load[i, : way.shape[0]]))
        sign, link_j, link_i = 1.0 if link > 0.0 else -1.0, link * per[j] / size[i], link * per[i] / size[j]
        held_j, held_i = np.float64(effect[j]), np.float64(effect[i])
        at_j, at_i = _pull(j, k, products, record, signs, root, load, moved, way), _pull(i, k, products, record, signs, root, load, moved, way)
        far_j, far_i, new_j, new_i = held_j * size[j], held_i * size[i], sign * held_i * size[j], sign * held_j * size[i]
        shift_j = curve[j, 0] / curve[j, 3] - at_j * per[j] - far_j - link_j * far_i
        shift_i = curve[i, 0] / curve[i, 3] - at_i * per[i] - far_i - link_i * far_j
        change = _together(curve, j, i, shift_j, shift_i, link_j, link_i, new_j, new_i) - _together(curve, j, i, shift_j, shift_i, link_j, link_i, far_j, far_i)
        change += _law_at(new_j, b, law[j, 0], law[j, 1]) + _law_at(new_i, a, law[i, 0], law[i, 1])
        change -= _law_at(far_j, a, law[j, 0], law[j, 1]) + _law_at(far_i, b, law[i, 0], law[i, 1])
        if change >= 0.0 or uniform < np.exp(change):
            effect[j], effect[i], node[j], node[i] = sign * held_i, sign * held_j, b, a
            _step(j, sign * held_i - held_j, root, table, load, moved, way)
            _step(i, sign * held_j - held_i, root, table, load, moved, way)


@compiled(nogil=True, error_model="numpy")
def _own_passes(products, k, record, signs, table, load, linked, partners, squares, own, row, size_here, rates, stretches, before, passes, root, effect, moved, way, sums):
    """The passes of a yes/no trait's chain (``_draw``), which has the overall size ``size_here``. An effect lies under one of the narrow nodes, ``node``, or at a point of all wide ones together, -1. ``size``: how many
    of a member's units its effect of 1 is, and ``per`` how many units a product of 1 with the residual moves it."""
    members, count, numbers = effect.shape[0], rates.shape[1], rates.shape[0]
    nodes = -(-count // _LANES) * _LANES
    less, summed = np.exp(0.5 * (size_here - own.largest[row])), sums.shape[0] - numbers
    curve, size, per, peak = np.empty((members, len(CURVE))), own.units[row, 0] / less, own.units[row, 1] / less, own.units[row, 2] / less
    for j in range(members):
        curve[j, 0], curve[j, 1], curve[j, 2], curve[j, 3] = own.curve[row, 0, j] * less, own.curve[row, 1, j] * less, own.curve[row, 2, j], own.curve[row, 3, j] * less * less
    # As many places as its own law has nodes: with those of a longer one beside it, a sum would be rounded in another order.
    law, close, starts, middle, node, longest = own.law[row, :, :, :count], np.ascontiguousarray(own.close[row][:, :, :nodes]), own.starts[row], own.middle[row], np.zeros(members, dtype=np.int64), nodes
    for j in range(members):
        longest = max(longest, starts[j + 1] - starts[j])
    narrow, tight, centre = np.empty(nodes, dtype=np.float32), np.empty(nodes, dtype=np.float32), np.empty(nodes, dtype=np.float32)
    wide, lines, powers, exponents = np.empty(longest, dtype=np.float32), np.empty(longest, dtype=np.float32), np.empty(longest, dtype=np.float32), np.empty(longest, dtype=np.int32)
    seen, seen_wide = np.zeros((members if numbers else 0, 2, nodes), dtype=np.float32), np.zeros(starts[members] - starts[0] if numbers else 0, dtype=np.float32)
    for turn in range(before + passes):
        for j in range(members):
            held = np.float64(effect[j])
            at = _pull(j, k, products, record, signs, root, load, moved, way)
            shift = curve[j, 0] / curve[j, 3] - at * per[j] - held * size[j] if squares[j] > 0.0 else 0.0
            half, start = (starts[j + 1] - starts[j]) // 2, starts[j] - starts[0]
            line = own.line[middle - half : middle + half]
            of_narrow, of_wide, first, last, mean, spread, steep = _weigh_own(
                line, own.mass[starts[j] : starts[j + 1]], own.whole[row, j], close[j], curve[j], peak[j], shift, tight, centre, narrow, wide, lines, powers, exponents,
            )
            total = of_narrow + of_wide
            if turn >= before:
                sums[0, j] += mean / size[j]
                sums[1, j] += mean / size[j] * mean / size[j]
                sums[2, j] += spread / size[j] / size[j]
                sums[3, j] += at + squares[j] * held
                if numbers:
                    _count_own(narrow, wide[first:last], np.float32(1.0 / total), tight, centre, steep, seen[j], seen_wide[start + first : start + last])
            chosen = np.random.random() * total
            if chosen < of_narrow:
                node[j] = _drawn_node(narrow, chosen / of_narrow)
                new = np.float64(centre[node[j]]) + np.sqrt(np.float64(close[j, 1, node[j]]) * np.float64(tight[node[j]])) * np.random.standard_normal()
            else:
                node[j], new = -1, np.float64(line[first + _drawn_node(wide[first:last], (chosen - of_narrow) / of_wide)])
            effect[j] = new / size[j]
            _step(j, np.float64(effect[j]) - held, root, table, load, moved, way)
        _trade_own(products, k, record, signs, table, load, linked, partners, curve, law, root, size, per, effect, node, moved, way)
    for number in range(numbers):
        for j in range(members):
            found = 0.0
            for m in range(count):
                found += rates[number, m] * np.float64(seen[j, 0, m]) + stretches[number, m] * np.float64(seen[j, 1, m])
            for p in range(starts[j], starts[j + 1]):
                found += np.float64(own.slopes[number, p]) * np.float64(seen_wide[p - starts[0]])
            sums[summed + number, j] = found


@compiled(parallel=True, nogil=True, error_model="numpy")
def _draw(chains, products, record, signs, tables, among, loads, lanes, left, linked, ends, partners, laws, own, owner, covered, sizes, squares, noise, before, passes, keys, effect, steps, found):
    """``before`` and ``passes`` Gibbs passes of each of the ``chains`` over a piece, trades after each, under the law of the chain's ``owner`` with its ``sizes`` added to all log
    variances: ``effect`` [chains, members] in place, the ``steps`` from what stands there, and in ``found`` [chains, ``SUMS`` and then the law's numbers, members]
    the sums of the ``passes``. ``loads`` with their ``lanes``, what is ``left`` (``_loads``) and who may trade (``links``) are by set of people's weights and covariates, and ``covered`` [traits] says
    which is a trait's. ``among`` [sets]: which of the ``tables`` [sets of weights, members, members] is that of its weights. ``own``: the likelihoods of the yes/no traits' records."""
    numbers = laws.rates.shape[1]
    summed = found.shape[1] - numbers
    for one in numba.prange(chains.shape[0]):
        k = chains[one]
        np.random.seed(keys[k])
        t, s, members = owner[k], noise[k], record.shape[0]
        table = tables[among[covered[t]]]
        count = laws.counts[t]
        mine, sums, load, root = effect[k], found[k], loads[covered[t]], signs * np.sqrt(squares[k] / left[covered[t]])
        moved, way = np.zeros(members, dtype=np.float32), np.zeros(lanes[covered[t]], dtype=np.float32)
        classes, log_density, grid, acts, log_scale = laws.classes[t], laws.log_density[t], laws.grid[t], laws.acts[t], laws.log_scale[t] + sizes[k]
        acting, resting = np.log(laws.acting[t]), np.log1p(-laws.acting[t])
        able, mates = linked[ends[covered[t]] : ends[covered[t] + 1]], partners[covered[t]]
        sums[:] = 0.0
        if own.which[t] >= 0:
            _own_passes(
                products, k, record, signs, table, load, able, mates, squares[k], own, own.which[t], sizes[k], laws.rates[t, :, :count], laws.stretches[t, :, :count], before, passes, root, mine, moved, way, sums,
            )
        else:
            node, nodes, least = np.zeros(members, dtype=np.int32), -(-count // _LANES) * _LANES, np.empty(members)
            terms, weights, powers = np.empty((members, _KINDS, nodes), dtype=np.float32), np.empty(nodes, dtype=np.float32), np.empty(nodes, dtype=np.float32)
            seen = np.zeros((members if numbers else 0, 2, nodes), dtype=np.float32)
            _lay_out(squares[k], log_scale, classes, log_density, grid, acts, acting, resting, count, s, terms, least)
            for turn in range(before + passes):
                for j in range(members):
                    held = np.float64(mine[j])
                    unit = 1.0 / max(squares[k, j] / s, _LEAST)
                    h = (_pull(j, k, products, record, signs, root, load, moved, way) + squares[k, j] * held) / s
                    pull = h * h * unit
                    total, middle, spread = _weigh(np.float32(0.5 * pull), terms[j, 0], terms[j, 1], terms[j, 2], terms[j, 3], weights, powers)
                    if turn >= before:
                        mean = h * unit * middle
                        sums[0, j] += mean
                        sums[1, j] += mean * mean
                        sums[2, j] += unit * middle + h * unit * h * unit * spread
                        sums[3, j] += h
                        if numbers:
                            _count_in(weights, np.float32(1.0 / total), np.float32(pull / total), seen[j])
                    chosen = _drawn_node(weights, np.random.random())
                    variance = unit * np.float64(terms[j, 2, chosen])
                    mine[j], node[j] = h * variance + np.sqrt(variance) * np.random.standard_normal(), chosen
                    _step(j, np.float64(mine[j]) - held, root, table, load, moved, way)
                _trade(
                    products, k, record, signs, table, load, able, mates, classes, squares[k], log_scale, log_density, grid, acts, acting, resting, s, root, mine, node, moved,
                    way,
                )
            for number in range(numbers):
                for j in range(members):
                    sums[summed + number, j] = _slope(laws.rates[t, number, :count], laws.stretches[t, number, :count], least[j], terms[j, 1], terms[j, 2], seen[j])
        for j in range(members):
            steps[k, j] = np.float64(mine[j]) - steps[k, j]


@compiled(nogil=True)
def _mark(table, least, partners):
    """Sets bit i of row j of ``partners`` [members, words] where the ``table`` links the two."""
    for j in range(table.shape[0]):
        for i in range(table.shape[0]):
            if i != j and abs(np.int64(table[j, i])) > least:
                partners[j, i // _WORD] |= np.uint64(1) << np.uint64(i % _WORD)


def links(tables: Iterable[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Who may trade places in a piece, by each of its ``tables`` of correlations: the members that have a partner, one table's after the other's, where each table's begin,
    and each member's partners [tables, members, words], bit i for member i. A row takes the same whoever is linked, so a fit knows it before it has a table; one for a longer
    stretch than the piece would only have more words."""
    linked, partners = list[np.ndarray](), list[np.ndarray]()
    for table in tables:
        partners.append(np.zeros((table.shape[0], -(-table.shape[0] // _WORD)), dtype=np.uint64))
        _mark(table, int(LINKED / _UNIT), partners[-1])
        linked.append(np.flatnonzero(partners[-1].any(axis=1)))
    return np.concatenate(linked), np.cumsum([0, *map(len, linked)]), np.stack(partners)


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


_IN_COMMON = ("its row", "its sign", "its log scale", "its square", "its log scale in the fit's own order")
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
    on_processor = single * (_KINDS + 2) * (nodes + _LANES)
    return common_bytes(members) + chains * (single * members + of_people * samples + at_piece * piece) + min(chains, numba.get_num_threads()) * on_processor * piece


def averaging_bytes(sets: int, members: int) -> int:
    """The host's bytes of the sums of ``sets`` of chains, in whose place their averages come at the end (``last_averages``), and of the visits that one set's are divided by, in both orders."""
    return np.dtype(np.float64).itemsize * (sets * len(SUMS) + len(("visits", "by piece"))) * members


def explained_bytes(members: int, covariates: int) -> int:
    """The host's bytes of what one set of ``covariates`` explains of each member (``_loads``), the loads filled up to whole lanes, and of who may trade places beside it (``links``)."""
    row = np.dtype(np.int64).itemsize + np.dtype(np.uint64).itemsize * -(-min(PIECE, members) // _WORD)
    return members * (np.dtype(np.float32).itemsize * -(-covariates // _LANES) * _LANES + np.dtype(np.float64).itemsize + row)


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
        self.lanes, broker = -(-self._directions.shape[1] // _LANES) * _LANES, current_broker()
        if broker is not None:
            broker.reserve(HOST, explained_bytes(members, self.lanes), "what covariates explain of each record, and its partners beside them").release_with(self)
        self.load, self.left = np.zeros((members, self.lanes), dtype=np.float32), np.empty(members)
        self.links: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def at(self, number: int, here: slice, genotypes: _Genotypes, table: np.ndarray) -> None:
        """The loads and partners of the members of the piece ``number``, whose correlations are the ``table``, are there afterwards."""
        if number not in self.links:
            load, self.left[here] = _loads(genotypes, self._directions, self.weights)
            self.load[here, : load.shape[1]], self.links[number] = load, links([_beside(table, load, self.left[here])])


class _Common(NamedTuple):
    """What the chains of one or several fits have together for a read, as the loop takes it (``_draw``)."""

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
    passes that count (``_draw``)."""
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
    for fit in fits:
        for trait, told in fit._told.items():
            if number not in told:
                fit._tell(trait, number, here, genotypes)
    terms = {place: fit._own[trait][:, here] for place, (fit, trait) in enumerate((fit, trait) for fit in fits for trait in fit.laws) if trait in fit._own}
    laws_here = _Laws(
        *common.laid, np.stack([fit._models.classes[one][here] for fit in fits for one in fit._first]), np.stack([law.log_scale[members] for law in laws]),
        np.stack([np.ones(members.size) if law.acting is None else law.acting[members] for law in laws]),
    )
    effect, squares = np.concatenate([fit.effect.take(members, axis=1) for fit in fits]), np.stack([values[here] for fit in fits for values in fit._models.squares])
    steps, found = effect.astype(np.float64), np.empty((len(effect), len(SUMS) + first._numbers, members.size))
    keys = np.array(
        [np.random.SeedSequence([fit._seed, trait, chain, fit.reads, number]).generate_state(1)[0] for fit in fits for trait, chain in fit._names.tolist()], dtype=np.int64,
    )
    signs, left, ends = first._signs[here], np.stack([own.left[here] for own in common.weighed]), np.cumsum([0, *map(len, linked)])
    for chains, likelihoods in shared_by_chains(terms, squares, laws_here, common.owner, common.sizes, products, genotypes.record, signs, effect):
        launch(
            _draw, chains, products, genotypes.record, signs, tables, common.among, loads, common.lanes, left, np.concatenate(linked), ends, np.concatenate(partners), laws_here, likelihoods, common.owner,
            common.covered, common.sizes, squares, common.noise, first._before, first._passes, keys, effect, steps, found,
        )
        del likelihoods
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
    record and the partners beside them (``_Weighed``). Those that ask for the same read also go through its pieces as one set where they can (``_OneSet``)."""

    _KEPT_IN = np.float32

    def __init__(
        self, source: Any, group: np.ndarray, sign: np.ndarray, adjusted: Sequence[Adjusted], parts: Sequence[Part], *, names: np.ndarray, sets: Sequence[int], passes: int, seed: int,
        before: int = 0, numbers: int = 0, yes_no: Mapping[int, Reference] | None = None,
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
        self.visits = np.zeros((int(self._sets.max()) + 1, len(self._pieces.bounds) - 1), dtype=np.int64)
        self._gather: Gather | None = None
        self._before, self._passes, self._numbers, self._seed, self.reads = before, passes, numbers, seed, 0
        # Within a read: whether one goes on, the pieces that had moved where it began in the middle, those that have by now, and what may save the fit after a block.
        self._reads_now, self._before_it, self._moved = False, 0, 0
        self._midway: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.saves: Callable[[], None] | None = None
        self._adjusted, self._common = list(adjusted), None
        self._by_trait: list[_Weighed | None] = [None] * traits.size
        self._about = dict(yes_no or {})
        self._told = {trait: set[int]() for trait in self._about}  # the pieces whose records have said what they have to about it
        self._asked = dict[int, Asked]()  # while there are others
        if broker is not None and self._about:
            of_member = np.dtype(np.float32).itemsize * len(_OWN) + np.dtype(np.float64).itemsize
            broker.reserve(HOST, len(self._about) * members * of_member, "the likelihoods that a yes/no trait's records have by themselves").release_with(self)
        self._own = {trait: np.zeros((len(_OWN), members), dtype=np.float32) for trait in self._about}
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
        self._about[trait], self._told[trait] = reference, set()
        self._asked.pop(trait, None)

    @cached_property
    def sums(self) -> np.ndarray:
        """[sets, ``SUMS`` and then the law's numbers, members]. Made when a read first adds to them: beside few chains they are most of what a trait holds."""
        return np.zeros((self.visits.shape[0], len(SUMS) + self._numbers, self.effect.shape[1]))

    def restart(self) -> None:
        """The sums begin again: what came before was the way there."""
        vars(self).pop("sums", None)
        self.visits[:] = 0

    def averages(self) -> np.ndarray:
        """[sets, ``SUMS`` and then the law's numbers, members]: the sums over the passes since ``restart``. A piece that no read has moved has none."""
        return self._over_visits(self.sums.copy())

    def last_averages(self) -> np.ndarray:
        """``averages`` in the place of the sums, which end with them."""
        sums = self.sums
        del self.sums
        return self._over_visits(sums)

    def _over_visits(self, sums: np.ndarray) -> np.ndarray:
        widths, visits = np.diff(self._pieces.bounds), np.empty(sums.shape[2])
        with np.errstate(invalid="ignore"):
            for own, of_pieces in zip(sums, self.visits, strict=True):
                visits[self._pieces.members] = np.repeat(of_pieces, widths)
                own /= visits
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
        """What each trait's people say of the members by the weights that they have (``_Weighed``), None before a read. Chains of the same traits can take it over: it is made again only where the weights
        are others by the next read."""
        return self._by_trait

    @weighed.setter
    def weighed(self, by_trait: list[_Weighed | None]) -> None:
        self._by_trait = list(by_trait)

    def _weigh_anew(self) -> None:
        """Every trait goes by the weights that its people have now. What it went by before is given back first, unless another still does, here or in other chains on the source."""
        in_use = self._source.kept().setdefault((_Weighed, self._pieces.key), weakref.WeakSet())
        weights = [np.square(mask) for mask in self._models.masks[self._first]]
        changed = [trait for trait, (own, now) in enumerate(zip(self._by_trait, weights)) if own is None or not np.array_equal(own.weights, now)]
        self._common = None
        for trait in changed:
            self._by_trait[trait] = None
        for trait in changed:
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
        """A read begins, each chain at its ``noise``, 1 for a yes/no trait. Only ``pieces`` move, or all; the effects of the others stay in the residuals.

        ``gather`` takes what the sums and the visits else would count, after each piece: its number, its members and their part of the sums, over this read alone.

        Where the read before broke off, for want of memory say, this is the same one, asked for again (``side_by_side``): it goes on after the last piece that moved."""
        self._gather = gather
        if self._reads_now and self._midway is None:
            self._midway = np.array(self._moved), self._carried, self._sums
            self._image[:] = 0.0
        if np.any(np.asarray(noise)[np.isin(self._names[:, 0], list(self._about))] != 1.0):
            raise ValueError("a yes/no trait's noise is in its weights")
        self._weigh_anew()
        self._open(noise, pieces)
        self._carried = self._carried.astype(np.float32)
        self._common = _Common.each_other([self])
        self._of_read, self._before_it = self._moving, 0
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
        self._reads_now, gathered, self._gather = False, self._gather is not None, None
        if not gathered:
            self.visits[:, list(self._of_read)] += self._passes * np.bincount(self._sets)[:, None]
        return self.residuals()

    def _genotypes(self, number: int, codes: SharedRows, rows: np.ndarray) -> _Genotypes:
        return self._common.tables[0].of(number, codes, rows)

    def _sweep_piece(self, number: int, here: slice, genotypes: _Genotypes) -> None:
        products = genotypes.codes.back(self._carried, self._sums, np.float32)
        _go_through(self, np.arange(self.model_count), [self], self._common, number, here, genotypes, products)

    def _tell(self, trait: int, number: int, here: slice, genotypes: _Genotypes) -> None:
        """What the records of a piece say of a yes/no ``trait`` about its reference."""
        first = int(np.flatnonzero(self._names[:, 0] == trait)[0])
        if trait not in self._asked:
            self._asked[trait] = Asked.about(self._about[trait], self._covariates[:, self._models.columns[first]])
        found = terms_of(genotypes.codes, self._asked[trait]).of(genotypes.record, self._signs[here])
        self._models.squares[first][here] = found.square
        for into, name in zip(self._own[trait], _OWN, strict=True):
            into[here] = getattr(found, name)
        self._told[trait].add(number)
        if len(self._told[trait]) == len(self._pieces.bounds) - 1:
            del self._asked[trait]

    def _take(self, number: int, members: np.ndarray, effect: np.ndarray, found: np.ndarray) -> None:
        """The ``effect`` [chains, members] that the draws of a piece left, and their sums, ``found`` [chains, ``SUMS`` and then the law's numbers, members]."""
        self.effect[:, members], self._moved = effect, number + 1
        if self._gather is None:
            for one, into in zip(found, self._sets):
                self.sums[into][:, members] += one
        else:
            of_sets = np.zeros((self.visits.shape[0], *found.shape[1:]))
            for one, into in zip(found, self._sets):
                of_sets[into] += one
            self._gather(number, members, of_sets)
