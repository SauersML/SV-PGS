"""A piece's records drawn anew in every chain: the compiled loops of ``piece_chains``.

A member's effect is drawn from its law given all others, its node summed over. The step comes off the others' products by the piece's table of correlations, less what the
covariates explain of them. A record's effect on a yes/no trait is drawn from the likelihood that it has by itself (``yes_no_terms``), at a noise of 1.

After every pass linked members may trade places: the effects of two records, with their nodes, or their negatives where the correlation is negative. Without that a chain
leaves an effect at the record that found it first. Which pair is proposed depends on the correlations beside the covariates alone, and a trade undoes itself, so it
is taken by the ratio of the posterior's densities."""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from contextlib import nullcontext
from typing import NamedTuple

import numba
import numpy as np

from sv_pgs.compiled import compiled
from sv_pgs.exponentials import exponential, natural
from sv_pgs.host_kernels import launch
from sv_pgs.lanes import LANES, ahead, every, exponentials, fused, largest, last, over, reached, read, read_whole, total, upwards, where, write
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.piece_sweeps import _UNIT, _add_row, _largest
from sv_pgs.yes_no_terms import (
    BEYOND, CURVE, NARROW, Terms, _end, _gain, _heights, _law_at, _leaning, _peak, _points, _TRADED, _traded, _wide_masses, in_units,
)

SUMS = ("mean", "square of the mean", "variance", "shift")
"""What the sums of a set are over its chains' passes over a member: of the conditional law's mean, its square, the variance and the shift h."""

# Which trades are proposed. The chains have the same posterior with any value; it changes how soon they cross between linked records.
LINKED = 0.3
"""Members with a correlation above this, beside the covariates, may trade places."""

NO_EFFECT = float(np.log(np.finfo(np.float64).tiny))
"""The log variance of a record without an effect. Its draws are 0 in the chains' single precision, and no other record trades effects with it."""

WORD = np.iinfo(np.uint64).bits
"""A member's partners are bits, so many to a word (``links``)."""

_LEAST = np.sqrt(np.finfo(np.float32).tiny)
"""A precision below this adds nothing to a node's own, so it counts as this one, and the shares stay numbers of single precision."""

_TERMS = ("level", "loss", "share")
"""What a member's laws take of each node, in single precision: the ``share`` of 1 / omega that is its variance once it is seen, the ``loss`` 1 - share, less the least of the member's nodes that count, and as
the ``level`` the log of its weight at a shift of 0, less the largest."""

KINDS = len(_TERMS)

_FAINT = np.float32(-80.0)
"""A node whose log weight is this far below the largest at a shift of 0 counts as none: a share of 2e-35 of the records. So every weight at any shift is a number of single precision, and the largest needn't be
known before the others are taken."""

# The lines that a core's first-level cache keeps beside each other: 32 rows of a table of 1,024 members are read a stretch of ``STRETCH`` at a time. It changes the time and what rounding leaves.
BLOCK = 32
"""So many members in a row have their steps taken off all others' products together: a number that is loaded once takes ``BLOCK`` steps, and the table comes in line by line."""

STRETCH = 64
"""The members whose products are moved together, eight registers of them: as many as wait for each other no longer than their steps take. A row of a table is filled up to whole ones."""


@compiled(nogil=True)
def _drawn_node(weights, uniform):
    """A node by its weight: first which of the ``LANES`` lanes, whose sums a processor makes at once, then which of its nodes. One whose weight rounding hides in the sum has none and is never drawn: it can
    be a place behind the law's own nodes, or the outermost point of a line. The last of the others takes what rounding leaves over."""
    a = b = c = d = e = f = g = h = np.float32(0.0)
    for at in range(0, weights.shape[0], LANES):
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
    for one in range(LANES):
        if total + lanes[one] > total:
            lane, left = one, target - reached
            reached += lanes[one]
            if reached > target:
                break
    node, whole, within = lane, np.float32(lanes[lane]), np.float32(0.0)
    for at in range(lane, weights.shape[0], LANES):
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
    of. The chains then sum the log evidence's slope in each, a part from every member; the loop knows nothing else of them. ``classes`` [members]: each one's row of the first two, in a byte, the first
    where None."""

    log_density: np.ndarray
    grid: np.ndarray
    log_scale: np.ndarray
    acting: np.ndarray | None = None
    acts: np.ndarray | None = None
    rates: np.ndarray | None = None
    stretches: np.ndarray | None = None
    classes: np.ndarray | None = None


class Laws(NamedTuple):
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


OWN_TERMS = tuple(name for name in Terms._fields if name != "square")
"""What a yes/no trait's member has beside its square."""

_UNITS = ("an effect of 1", "a product of 1 with the residual", "the likelihood's peak")
"""What is told in a yes/no trait's member's own units: how large each is there."""

_OF_LAW = ("log weight", "variance", "log density at no effect")
"""What a yes/no trait's member keeps of each node, the last but for a factor that all of them have."""

_NOTHING = np.float32(np.log(np.finfo(np.float32).eps))
"""The log of a share that rounding in single precision hides."""


class Likelihoods(NamedTuple):
    """What the visits to a yes/no trait's records need and all its chains share, for the members of one piece; ``which`` [traits] is a trait's row in the others, -1 for a measured one. All is as for a chain with
    the ``largest`` [rows] of their overall sizes. In units that are smaller by the root of what another chain's size is less, the same law and the same points are its own.

    ``curve`` [rows, ``CURVE``, members], and in ``units`` [rows, ``_UNITS``, members] how many units an effect of 1 is, how many a product of 1 with the residual moves it, and where the likelihood has its peak. ``law`` [rows,
    members, ``_OF_LAW``, nodes] is what it says of the nodes, and in ``close`` are the first two of the narrow ones, in single precision and filled up to whole lanes. The others are summed over points, and ``whole`` [rows,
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


def all_measured(traits: int, members: int) -> Likelihoods:
    """That none of the ``traits`` is a yes/no one."""
    return _own_of(np.full(traits, -1, dtype=np.int64), np.empty(0), np.empty((0, len(CURVE), members)), np.empty((0, len(_UNITS), members)), 0)


def _own_of(which: np.ndarray, largest: np.ndarray, curve: np.ndarray, units: np.ndarray, nodes: int) -> Likelihoods:
    """``Likelihoods`` without points yet, its laws of so many ``nodes`` still to be filled in."""
    rows, members, single = largest.shape[0], curve.shape[2], np.float32
    return Likelihoods(
        which, largest, curve, units, np.empty((rows, members, len(_OF_LAW), nodes)), np.empty((rows, members, 2, -(-nodes // LANES) * LANES), dtype=single), np.empty((rows, members), dtype=single),
        np.empty(0, dtype=single), np.empty(rows, dtype=np.int64), np.zeros((rows, members + 1), dtype=np.int64), np.empty(0, dtype=single), np.empty((0, 0), dtype=single),
    )


@compiled(parallel=True, nogil=True, error_model="numpy")
def _own_units(terms, squares, curve, units):
    """``curve`` and ``units`` (``Likelihoods``) of members with the ``terms`` [rows, ``OWN_TERMS``, members] and ``squares`` [rows, members]."""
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
    """``law``, ``close`` and ``whole`` of an ``Likelihoods`` whose rows are these ``traits``, and how far out each member's effects can be [rows, members]. Numba leaves out what is written to an array it finds in a tuple, so
    each has its own name here."""
    members = ends.shape[1]
    for one in numba.prange(ends.shape[0] * members):
        row, j = np.int64(one) // members, np.int64(one) % members
        t = traits[row]
        of, size, widest, whole = laws.classes[t, j], units[row, 0, j], 0.0, 0.0
        acting, resting, scale = np.log(laws.acting[t, j]), np.log1p(-laws.acting[t, j]), laws.log_scale[t, j] + largest[row] + 2.0 * np.log(size)
        law, close = own_law[row, j], own_close[row, j]
        close[0], close[1] = -np.inf, 0.0
        for m in range(laws.counts[t]):
            law[0, m] = _worth(laws.log_density[t, of], laws.acts[t], acting, resting, m)
            law[1, m] = np.exp(laws.log_scale[t, j] + largest[row] + laws.grid[t, of, m]) * size * size
            law[2, m] = law[0, m] - 0.5 * (scale + laws.grid[t, of, m])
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


def shared_by_chains(terms, squares, laws, owner, sizes, products, record, signs, effect) -> Iterator[tuple[np.ndarray, Likelihoods]]:
    """All chains in lots, the numbers of each lot's with the ``Likelihoods`` they need, before any of them moves. ``terms`` {trait: [``OWN_TERMS``, members]} are those of the yes/no traits, by the place of a trait's law in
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
    middles = np.array([-(-far.size // LANES) * LANES for far, _apart in points])
    outwards = [np.pad(far, (0, middle - far.size), mode="edge") for (far, _apart), middle in zip(points, middles)]
    line = np.concatenate([way for far in outwards for way in (-far[-1:], -far[:0:-1], far)])
    apart = np.concatenate([np.pad(way, (middle, middle - way.size)) for (_far, way), middle in zip(points, middles)])
    counts = np.where(own.whole > -np.inf, 2 * LANES * (halves // LANES + 1), 0)
    of_row, longest, chains = counts.sum(axis=1), counts.max(axis=1), np.bincount(row[row >= 0], minlength=traits.size)
    own = own._replace(line=line.astype(np.float32), middle=2 * np.cumsum(middles) - middles)
    # A processor holds what its chain has seen of its members' points and, for one member at a time, what ``_weigh_own`` fills.
    standing, single, first = sum(part.nbytes for part in own) + gains.nbytes + line.nbytes + apart.nbytes, np.dtype(np.float32).itemsize, 0
    while first < traits.size:
        together, on_processor = np.cumsum(of_row[first:]), np.maximum.accumulate((numbers > 0) * of_row[first:] + len(("wide", "heights")) * longest[first:])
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
    """The fields of ``Laws`` that all pieces share. A shorter lattice ends in zeros, which the loop doesn't read."""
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
    # 0x5555555555555555, 0x3333333333333333, 4, 0xf0f0f0f0f0f0f0f, 0x101010101010101, 56: the masks and shifts that count the ones of a word of 64 bits
    # (Warren, Hacker's Delight, section 5-1).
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
    return at * WORD + _ones((word & (~word + np.uint64(1))) - np.uint64(1))


@compiled(nogil=True)
def random_bits(bits, state, stride):
    """64 random bits in each of ``bits``, and the ``state`` after them: one of the sequences of Steele, Lea and Flood (2014), the one that its ``stride`` names, an odd number."""
    # 30, 27, 31, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB: the shifts and factors with which they mix a counter's bits (SplitMix64, variant 13 of Stafford).
    for i in range(bits.shape[0]):
        word = state + np.uint64(i + 1) * stride
        word = (word ^ (word >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        word = (word ^ (word >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        bits[i] = word ^ (word >> np.uint64(31))
    return state + np.uint64(bits.shape[0]) * stride


# As many bits as a number of single precision has digits, and as many as a whole number of 32 bits has beside its sign (IEEE 754).
_DIGITS, _POSITIVE = 24, 31

_SINE = tuple(np.float32((-1.0) ** term * (np.pi / 2.0) ** (2 * term + 1) / np.prod(np.arange(1.0, 2.0 * term + 2.0))) for term in range(6))
"""The series of the sine of a quarter turn times x, for x from 0 to 1: the next term is below the last digit."""


@compiled(nogil=True)
def _uniforms(bits, first, second):
    """Two numbers from 0 to below 1 from each of ``bits``."""
    for i in range(bits.shape[0]):
        first[i] = np.float32(np.int32(bits[i] >> np.uint64(64 - _DIGITS))) * np.float32(0.5**_DIGITS)
        second[i] = np.float32(np.int32(bits[i] & np.uint64(2**_DIGITS - 1))) * np.float32(0.5**_DIGITS)


@compiled(nogil=True, error_model="numpy", fastmath={"contract"})
def _waits(bits, found):
    """Minus the logarithms of two uniform numbers from each of ``bits``, beside each other's places."""
    half = bits.shape[0]
    for i in range(half):
        found[i] = -natural((np.float32(np.int32(bits[i] >> np.uint64(64 - _POSITIVE))) + np.float32(0.5)) * np.float32(0.5**_POSITIVE))
        found[half + i] = -natural((np.float32(np.int32(bits[i] & np.uint64(2**_POSITIVE - 1))) + np.float32(0.5)) * np.float32(0.5**_POSITIVE))


@compiled(nogil=True, fastmath={"contract"})
def _sine(x):
    a, b, c, d, e, f = _SINE
    square = x * x
    return x * (a + square * (b + square * (c + square * (d + square * (e + square * f)))))


@compiled(nogil=True, error_model="numpy", fastmath={"contract"})
def _normals(bits, found):
    """Two independent numbers of the standard normal law from each of ``bits`` (Box and Muller 1958): how far out, at what angle of a quarter turn, and two signs."""
    half, one = bits.shape[0], np.float32(1.0)
    for i in range(half):
        far = np.sqrt(np.float32(-2.0) * natural((np.float32(np.int32(bits[i] >> np.uint64(64 - _POSITIVE))) + np.float32(0.5)) * np.float32(0.5**_POSITIVE)))
        turn = np.float32(np.int32((bits[i] >> np.uint64(2)) & np.uint64(2**_DIGITS - 1))) * np.float32(0.5**_DIGITS)
        found[i] = far * _sine(turn) * (one - np.float32(np.int32((bits[i] & np.uint64(1)) << np.uint64(1))))
        found[half + i] = far * _sine(one - turn) * (one - np.float32(np.int32(bits[i] & np.uint64(2))))


@compiled(nogil=True, error_model="numpy", forceinline=True)
def _grown(small):
    """log(1 + small) for numbers from 0 to 1: twice the series of the inverse hyperbolic tangent of x = small / (2 + small), a third at the most."""
    two = every(np.float32(2.0))
    x = over(small, two + small)
    square = x * x
    # 3, 5, 7, 9, 11: the odd numbers under the powers of that series. The next is below the last digit.
    series = fused(square, every(np.float32(1.0 / 11.0)), every(np.float32(1.0 / 9.0)))
    series = fused(series, square, every(np.float32(1.0 / 7.0)))
    series = fused(series, square, every(np.float32(1.0 / 5.0)))
    series = fused(series, square, every(np.float32(1.0 / 3.0)))
    return two * fused(series * square, x, x)


@compiled(nogil=True, error_model="numpy")
def _lay_out(middle, classes, log_density, grid, acts, acting, resting, terms, least):
    """``terms`` [members, ``_TERMS``, nodes] and the ``least`` loss of each member. A node has the log variance ``middle`` [members] + ``grid`` [classes, nodes] in units of 1 / omega. The nodes are filled up to whole
    lanes with some that have no weight."""
    nodes = grid.shape[1]
    zero, one, half, none, faint = every(np.float32(0.0)), every(np.float32(1.0)), every(np.float32(0.5)), every(np.float32(-np.inf)), every(_FAINT)
    for j in range(middle.shape[0]):
        of, to = np.int64(classes[j]) * nodes, j * KINDS * nodes
        here, act, rest, top = every(middle[j]), every(acting[j]), every(resting[j]), none
        for at in range(0, nodes, LANES):
            # With y the log of the variance times omega, the share is e^y / (1 + e^y). All comes from e^-|y|, never above 1.
            y = read(grid, of + at) + here
            down = where(y, zero, y, zero)
            small = exponentials((y - down) - down)
            whole = over(one, one + small)
            less = small * whole
            level = read(log_density, of + at) + where(read(acts, at), zero, act, rest) - half * (down + _grown(small))
            top = where(level, top, level, top)
            write(terms, to + at, level)
            write(terms, to + nodes + at, where(y, zero, less, whole))
            write(terms, to + 2 * nodes + at, where(y, zero, whole, less))
        highest, lost, most = every(largest(top)), zero - one, zero
        for at in range(0, nodes, LANES):
            level, loss, share = read(terms, to + at) - highest, read(terms, to + nodes + at), read(terms, to + 2 * nodes + at)
            write(terms, to + at, where(level, faint, level, none))
            lost, most = where(level, faint, where(zero - loss, lost, zero - loss, lost), lost), where(level, faint, where(share, most, share, most), most)
        least[j], widest = -largest(lost), largest(most)
        # Of two numbers near each other the difference has the digits of the smaller kind: of the shares or of what they leave.
        for at in range(0, nodes, LANES):
            if widest < np.float32(0.5):
                write(terms, to + nodes + at, every(widest) - read(terms, to + 2 * nodes + at))
            else:
                write(terms, to + nodes + at, read(terms, to + nodes + at) - every(least[j]))


@compiled(nogil=True)
def _inner(a, at, b, to, count):
    """The sum of ``count`` products, whole lanes of them, of ``a`` from ``at`` on with ``b`` from ``to`` on."""
    found = every(np.float32(0.0))
    for c in range(0, count, LANES):
        found = fused(read(a, at + c), read(b, to + c), found)
    return total(found)


@compiled(nogil=True)
def _close(table, load, lanes, first, close):
    """``close`` [members of a block, ``BLOCK``]: the correlations beside the covariates of the members from ``first`` on with each other."""
    for r in range(close.shape[0]):
        close[r] = np.float32(0.0)
        for q in range(close.shape[0]):
            close[r, q] = np.float32(table[first + r, first + q]) * np.float32(_UNIT) - _inner(load, (first + r) * load.shape[1], load, (first + q) * load.shape[1], lanes)


@compiled(nogil=True)
def _move_all(table, first, sizes, moved):
    """``moved`` after the steps ``sizes`` of the members from ``first`` on: every member's correlations with them."""
    wide = moved.shape[0]
    for start in range(0, wide, STRETCH):
        a, b, c, d = read(moved, start), read(moved, start + LANES), read(moved, start + 2 * LANES), read(moved, start + 3 * LANES)
        e, f, g, h = read(moved, start + 4 * LANES), read(moved, start + 5 * LANES), read(moved, start + 6 * LANES), read(moved, start + 7 * LANES)
        for r in range(sizes.shape[0]):
            size, at = every(sizes[r]), (first + r) * wide + start
            ahead(table, at + STRETCH)
            ahead(table, at + STRETCH + STRETCH // 2)
            a, b = fused(read_whole(table, at), size, a), fused(read_whole(table, at + LANES), size, b)
            c, d = fused(read_whole(table, at + 2 * LANES), size, c), fused(read_whole(table, at + 3 * LANES), size, d)
            e, f = fused(read_whole(table, at + 4 * LANES), size, e), fused(read_whole(table, at + 5 * LANES), size, f)
            g, h = fused(read_whole(table, at + 6 * LANES), size, g), fused(read_whole(table, at + 7 * LANES), size, h)
        write(moved, start, a)
        write(moved, start + LANES, b)
        write(moved, start + 2 * LANES, c)
        write(moved, start + 3 * LANES, d)
        write(moved, start + 4 * LANES, e)
        write(moved, start + 5 * LANES, f)
        write(moved, start + 6 * LANES, g)
        write(moved, start + 7 * LANES, h)


@compiled(nogil=True)
def _move_two(table, j, of_j, i, of_i, moved):
    """``moved`` after a step of each of two members."""
    wide, first, second = moved.shape[0], every(of_j), every(of_i)
    for start in range(0, wide, LANES):
        write(moved, start, fused(read_whole(table, j * wide + start), first, fused(read_whole(table, i * wide + start), second, read(moved, start))))


@compiled(nogil=True)
def _towards(way, load, member, size):
    """``way`` after a step of a ``member``: what the covariates say of it."""
    at = member * load.shape[1]
    for c in range(0, way.shape[0], LANES):
        write(way, c, fused(read(load, at + c), every(size), read(way, c)))


@compiled(nogil=True, error_model="numpy")
def _visit(first, close, terms, start, own, per, uniform, other, normal, counts, effect, node, moved, load, way, weights, upto, here, sizes, tally, seen):
    """Each member of a block in turn is drawn given all others; ``sizes`` are its steps in the units of ``moved``. An effect is told in the units in which its likelihood has the width 1. There it has the pull ``start`` when the
    visits to the piece begin, ``per`` is how much a step of another moves it for each unit of their correlation, and ``own`` is 1, or 0 for a member that doesn't vary. Where the pass ``counts``, the law's mean, its
    square, the variance and the pull go into the ``tally`` [members, 4], and the nodes' weights, plain and times the squared pull, into ``seen``."""
    rows, nodes, zero = sizes.shape[0], terms.shape[2], every(np.float32(0.0))
    for r in range(rows):
        here[r] = moved[first + r] - _inner(load, (first + r) * load.shape[1], way, 0, way.shape[0])
    for r in range(rows):
        j, held = first + r, effect[first + r]
        pull = start[j] + own[j] * held - per[j] * here[r]
        square, at = pull * pull, j * KINDS * nodes
        half = every(np.float32(-0.5) * square)
        whole = middle = lost = spread = zero
        for v in range(0, nodes, LANES):
            loss = read(terms, at + nodes + v)
            weight = exponentials(fused(half, loss, read(terms, at + v)))
            whole, middle = whole + weight, fused(weight, read(terms, at + 2 * nodes + v), middle)
            weight_lost = weight * loss
            lost, spread = lost + weight_lost, fused(weight_lost, loss, spread)
            write(weights, v, weight)
            write(upto, v, whole)
        sums = upwards(whole)
        everything = last(sums)
        # First a lane by the sums of the lanes, then a node by the sums within it.
        lane = reached(whole, sums, every(uniform[j] * everything))
        within, before = other[j] * upto[nodes - LANES + lane], 0
        for v in range(0, nodes - LANES, LANES):
            before += upto[v + lane] <= within
        chosen = before * LANES + lane
        variance = terms[j, 2, chosen]
        new = pull * variance + np.sqrt(variance) * normal[j]
        size = per[j] * (new - held)
        effect[j], node[j], sizes[r] = new, chosen, size * np.float32(_UNIT)
        step, to = every(size), r * BLOCK
        for q in range(0, BLOCK, LANES):
            write(here, q, fused(step, read(close, to + q), read(here, q)))
        if counts:
            often = np.float32(1.0) / everything
            mean, share = pull * (total(middle) * often), total(lost) * often
            tally[j, 0] += mean
            tally[j, 1] += mean * mean
            tally[j, 2] += total(middle) * often + square * max(total(spread) * often - share * share, np.float32(0.0))
            tally[j, 3] += pull
            if seen.shape[0]:
                to, plain, pulled = j * 2 * nodes, every(often), every(often * square)
                for v in range(0, nodes, LANES):
                    weight = read(weights, v)
                    write(seen, to + v, fused(weight, plain, read(seen, to + v)))
                    write(seen, to + nodes + v, fused(weight, pulled, read(seen, to + nodes + v)))


@compiled(nogil=True, error_model="numpy")
def _trade(table, load, linked, mates, partners, classes, prior, narrow, acts, chance, precise, unit, start, own, per, bits, waits, effect, node, moved, way):
    """As many proposals as members have a partner: two linked ones trade their effects and nodes. Each takes the same random numbers whatever comes of it, so the draws that follow don't hang on records without an
    effect. ``prior`` [classes, nodes]: a node's log weight less half its log variance, ``narrow`` 1 over its variance, both but for what is the member's own: its log ``chance`` [2, members] at rest and to act, and
    ``precise``, 1 over its scale. An effect of 1 has ``unit`` in the units of its likelihood."""
    count = np.uint64(linked.shape[0])
    for proposal in range(linked.shape[0]):
        # The upper and the lower half of the bits times a number below 2^32: the upper half of that is a number below it.
        j = linked[np.int64(((bits[proposal] >> np.uint64(32)) * count) >> np.uint64(32))]
        i = _partner(partners[j], np.int64(((bits[proposal] & np.uint64(2**32 - 1)) * np.uint64(mates[j])) >> np.uint64(32)))
        between = np.float64(table[j, i]) * _UNIT - np.float64(_inner(load, j * load.shape[1], load, i * load.shape[1], way.shape[0]))
        link = np.float64(per[i]) * np.float64(per[j]) * between
        sign = 1.0 if link > 0.0 else -1.0
        held_j, held_i, a, b = np.float64(effect[j]), np.float64(effect[i]), node[j], node[i]
        new_j, new_i = sign * held_i * unit[j] / unit[i], sign * held_j * unit[i] / unit[j]
        step_j, step_i = new_j - held_j, new_i - held_i
        at_j = np.float64(start[j]) - np.float64(per[j]) * np.float64(moved[j] - _inner(load, j * load.shape[1], way, 0, way.shape[0]))
        at_i = np.float64(start[i]) - np.float64(per[i]) * np.float64(moved[i] - _inner(load, i * load.shape[1], way, 0, way.shape[0]))
        change = step_j * at_j + step_i * at_i - 0.5 * (step_j * step_j * own[j] + step_i * step_i * own[i]) - step_i * step_j * link
        of_j, of_i, act_a, act_b = classes[j], classes[i], np.int64(acts[a]), np.int64(acts[b])
        change += prior[of_j, b] + chance[act_b, j] + prior[of_i, a] + chance[act_a, i] - prior[of_j, a] - chance[act_a, j] - prior[of_i, b] - chance[act_b, i]
        raw_j, raw_i = held_j / unit[j], held_i / unit[i]
        change -= 0.5 * (raw_i * raw_i * (precise[j] * narrow[of_j, b] - precise[i] * narrow[of_i, b]) + raw_j * raw_j * (precise[i] * narrow[of_i, a] - precise[j] * narrow[of_j, a]))
        if change > -np.float64(waits[proposal]):
            effect[j], effect[i], node[j], node[i] = np.float32(new_j), np.float32(new_i), b, a
            of_step, on_step = np.float32(per[j] * step_j), np.float32(per[i] * step_i)
            _move_two(table, j, of_step * np.float32(_UNIT), i, on_step * np.float32(_UNIT), moved)
            _towards(way, load, j, of_step)
            _towards(way, load, i, on_step)


@compiled(nogil=True)
def _slopes(rates, stretches, terms, least, seen, sums):
    """``sums`` [numbers, members]: the sum over a law's nodes of what the visits have ``seen`` of them, each node's weight and its weight times h^2 / omega, times the slope of the node's own evidence. The
    evidence of variance v is -log(1 + v omega) / 2 + h^2 / omega share / 2, whose slope in log v is share (loss h^2 / omega - 1) / 2."""
    nodes, half = terms.shape[2], every(np.float32(0.5))
    for j in range(least.shape[0]):
        at, to, lost = j * KINDS * nodes, j * 2 * nodes, every(least[j])
        for number in range(rates.shape[0]):
            found = every(np.float32(0.0))
            for v in range(0, nodes, LANES):
                often = read(seen, to + v)
                slope = half * read(terms, at + 2 * nodes + v) * (fused(lost + read(terms, at + nodes + v), read(seen, to + nodes + v), every(np.float32(0.0))) - often)
                found = found + fused(read(rates, number * nodes + v), often, read(stretches, number * nodes + v) * slope)
            sums[number, j] = total(found)


@compiled(nogil=True, error_model="numpy")
def _passes(table, close, load, lanes, linked, mates, partners, laws, t, size, squares, noise, left, record, signs, products, k, before, passes, state, stride, effect, sums):
    """The passes of a measured trait's chain over a piece (``draw``)."""
    members, count, numbers = record.shape[0], laws.counts[t], laws.rates.shape[1]
    nodes, summed = -(-count // LANES) * LANES, sums.shape[0] - numbers
    single = np.float32
    # The law's nodes in single precision, filled up to whole lanes.
    log_density, grid = np.full((laws.grid.shape[1], nodes), -np.inf, dtype=single), np.zeros((laws.grid.shape[1], nodes), dtype=single)
    acts, rates, stretches = np.zeros(nodes, dtype=single), np.zeros((numbers, nodes), dtype=single), np.zeros((numbers, nodes), dtype=single)
    prior, narrow = np.empty((laws.grid.shape[1], count)), np.empty((laws.grid.shape[1], count))
    for m in range(count):
        acts[m] = laws.acts[t, m]
        for of in range(laws.grid.shape[1]):
            log_density[of, m], grid[of, m] = laws.log_density[t, of, m], laws.grid[t, of, m]
            prior[of, m], narrow[of, m] = laws.log_density[t, of, m] - 0.5 * laws.grid[t, of, m], np.exp(-laws.grid[t, of, m])
        for number in range(numbers):
            rates[number, m], stretches[number, m] = laws.rates[t, number, m], laws.stretches[t, number, m]
    middle, start, own, per, drawn = np.empty(members, dtype=single), np.empty(members, dtype=single), np.empty(members, dtype=single), np.empty(members, dtype=single), np.empty(members, dtype=single)
    unit, precise, chance, classes = np.empty(members), np.empty(members), np.empty((2, members)), laws.classes[t]
    acting, resting = np.empty(members, dtype=single), np.empty(members, dtype=single)
    for j in range(members):
        omega = max(squares[j] / noise, _LEAST)
        unit[j] = np.sqrt(omega)
        chance[0, j], chance[1, j] = np.log1p(-laws.acting[t, j]), np.log(laws.acting[t, j])
        resting[j], acting[j] = chance[0, j], chance[1, j]
        middle[j], precise[j] = laws.log_scale[t, j] + size + np.log(omega), np.exp(-(laws.log_scale[t, j] + size))
        start[j], own[j] = signs[j] * products[record[j], k] / (noise * unit[j]), squares[j] / noise / omega
        per[j], drawn[j] = signs[j] * np.sqrt(squares[j] / (left[j] * noise)) / unit[j], effect[j] * unit[j]
    terms, least = np.empty((members, KINDS, nodes), dtype=single), np.empty(members, dtype=single)
    _lay_out(middle, classes, log_density, grid, acts, acting, resting, terms, least)
    moved, way, node = np.zeros(table.shape[1], dtype=single), np.zeros(lanes, dtype=single), np.zeros(members, dtype=np.int64)
    tally, seen = np.zeros((members, 4), dtype=single), np.zeros((members if numbers else 0, 2, nodes), dtype=single)
    weights, upto, here, sizes = np.empty(nodes, dtype=single), np.empty(nodes, dtype=single), np.zeros(BLOCK, dtype=single), np.empty(BLOCK, dtype=single)
    pairs, proposals = (members + 1) // 2, linked.shape[0]
    bits, uniform, other = np.empty(members, dtype=np.uint64), np.empty(members, dtype=single), np.empty(members, dtype=single)
    normal, waits = np.empty(2 * pairs, dtype=single), np.empty(2 * pairs, dtype=single)
    for turn in range(before + passes):
        state = random_bits(bits, state, stride)
        _uniforms(bits, uniform, other)
        state = random_bits(bits[:pairs], state, stride)
        _normals(bits[:pairs], normal)
        for first in range(0, members, BLOCK):
            steps = sizes[: min(BLOCK, members - first)]
            _visit(first, close[first : first + BLOCK], terms, start, own, per, uniform, other, normal, turn >= before, drawn, node, moved, load, way, weights, upto, here, steps, tally, seen)
            _move_all(table, first, steps, moved)
            for r in range(steps.shape[0]):
                _towards(way, load, first + r, steps[r] * single(1.0 / _UNIT))
        if proposals:
            state = random_bits(bits[:pairs], state, stride)
            _waits(bits[:pairs], waits)
            state = random_bits(bits[:proposals], state, stride)
            _trade(table, load, linked, mates, partners, classes, prior, narrow, acts, chance, precise, unit, start, own, per, bits, waits, drawn, node, moved, way)
    if numbers:
        _slopes(rates, stretches, terms, least, seen, sums[summed:])
    for j in range(members):
        per_unit = 1.0 / unit[j]
        effect[j] = drawn[j] * per_unit
        sums[0, j], sums[1, j] = tally[j, 0] * per_unit, tally[j, 1] * per_unit * per_unit
        sums[2, j], sums[3, j] = tally[j, 2] * per_unit * per_unit, tally[j, 3] * unit[j]


@compiled(nogil=True, error_model="numpy", fastmath={"contract"})
def _massed(heights, mass, base, wide):
    """The log weights ``wide`` of some points, whose log likelihood against no effect is ``heights`` less ``base``; the largest."""
    for p in range(heights.shape[0]):
        wide[p] = (heights[p] - base) + mass[p]
    return _largest(wide)


@compiled(nogil=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _weigh_own(line, mass, whole, close, curve, peak, shift, tight, centre, narrow, wide, heights):
    """The weights of a yes/no trait's ``narrow`` nodes and of its points on the ``line`` in ``wide``, the sums of both, which points have any, and the effect's mean and variance, in its unit. It has the mean ``centre`` and the variance
    ``tight`` times its own under a narrow node.

    The points are taken in blocks, from no effect and the likelihood's peak outwards. Beyond both the likelihood only falls: where it, times all of the law's mass, is ``_NOTHING`` beside the largest weight, no point
    further out counts. The first block has the points next to both and eight more on either side, which nearly every visit needs: a loop over all of them costs little more than one over eight."""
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
        place = min(max(middle + place if peak > shift else middle - place, 0), end - 1) // LANES * LANES
        first, last = max(min(place, middle - LANES) - LANES, 0), min(max(place, middle) + 2 * LANES, end)
        a, b, c, d, e = np.float32(shift), np.float32(pull), np.float32(bend), np.float32(share), np.float32(square)
        _heights(line[first:last], a, b, c, d, e, heights[first:last])
        base = heights[middle]
        most = max(most, _massed(heights[first:last], mass[first:last], base, wide[first:last]))
        while last < end and (heights[last - 1] - base) + whole > most + _NOTHING:
            here = slice(last, last + LANES)
            _heights(line[here], a, b, c, d, e, heights[here])
            most = max(most, _massed(heights[here], mass[here], base, wide[here]))
            last += LANES
        while first > 0 and (heights[first] - base) + whole > most + _NOTHING:
            here = slice(first - LANES, first)
            _heights(line[here], a, b, c, d, e, heights[here])
            most = max(most, _massed(heights[here], mass[here], base, wide[here]))
            first -= LANES
    of_narrow = of_wide = middle_narrow = middle_wide = spread = np.float32(0.0)
    for node in range(narrow.shape[0]):
        narrow[node] = exponential(narrow[node] - most) * np.sqrt(tight[node])
        of_narrow += narrow[node]
        middle_narrow += narrow[node] * centre[node]
    for p in range(first, last):
        wide[p] = exponential(wide[p] - most)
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
def _trade_own(products, k, record, signs, table, load, linked, partners, curve, law, root, size, per, effect, node, moved, way, chances, along, shares, times):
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
        change = _traded(curve[j], curve[i], shift_j, shift_i, link_j, link_i, far_j, far_i, new_j, new_i, along, shares, times)
        change += _law_at(new_j, b, law[j], chances) + _law_at(new_i, a, law[i], chances)
        change -= _law_at(far_j, a, law[j], chances) + _law_at(far_i, b, law[i], chances)
        if change >= 0.0 or uniform < np.exp(change):
            effect[j], effect[i], node[j], node[i] = sign * held_i, sign * held_j, b, a
            _step(j, sign * held_i - held_j, root, table, load, moved, way)
            _step(i, sign * held_j - held_i, root, table, load, moved, way)


@compiled(nogil=True, error_model="numpy")
def _own_passes(products, k, record, signs, table, load, linked, partners, squares, own, row, size_here, rates, stretches, before, passes, root, effect, moved, way, sums):
    """The passes of a yes/no trait's chain (``draw``), which has the overall size ``size_here``. An effect lies under one of the narrow nodes, ``node``, or at a point of all wide ones together, -1. ``size``: how many
    of a member's units its effect of 1 is, and ``per`` how many units a product of 1 with the residual moves it."""
    members, count, numbers = effect.shape[0], rates.shape[1], rates.shape[0]
    nodes = -(-count // LANES) * LANES
    less, summed = np.exp(0.5 * (size_here - own.largest[row])), sums.shape[0] - numbers
    curve, size, per, peak = np.empty((members, len(CURVE))), own.units[row, 0] / less, own.units[row, 1] / less, own.units[row, 2] / less
    for j in range(members):
        curve[j, 0], curve[j, 1], curve[j, 2], curve[j, 3] = own.curve[row, 0, j] * less, own.curve[row, 1, j] * less, own.curve[row, 2, j], own.curve[row, 3, j] * less * less
    # As many places as its own law has nodes: with those of a longer one beside it, a sum would be rounded in another order.
    law, close, starts, middle, node, longest = own.law[row, :, :, :count], np.ascontiguousarray(own.close[row][:, :, :nodes]), own.starts[row], own.middle[row], np.zeros(members, dtype=np.int64), nodes
    for j in range(members):
        longest = max(longest, starts[j + 1] - starts[j])
    narrow, tight, centre = np.empty(nodes, dtype=np.float32), np.empty(nodes, dtype=np.float32), np.empty(nodes, dtype=np.float32)
    wide, heights, chances = np.empty(longest, dtype=np.float32), np.empty(longest, dtype=np.float32), np.empty(count, dtype=np.float32)
    along, shares, times = np.empty(_TRADED, dtype=np.float32), np.empty(_TRADED, dtype=np.float32), np.empty(_TRADED, dtype=np.float32)
    seen, seen_wide = np.zeros((members if numbers else 0, 2, nodes), dtype=np.float32), np.zeros(starts[members] - starts[0] if numbers else 0, dtype=np.float32)
    for turn in range(before + passes):
        for j in range(members):
            held = np.float64(effect[j])
            at = _pull(j, k, products, record, signs, root, load, moved, way)
            shift = curve[j, 0] / curve[j, 3] - at * per[j] - held * size[j] if squares[j] > 0.0 else 0.0
            half, start = (starts[j + 1] - starts[j]) // 2, starts[j] - starts[0]
            line = own.line[middle - half : middle + half]
            of_narrow, of_wide, first, last, mean, spread, steep = _weigh_own(
                line, own.mass[starts[j] : starts[j + 1]], own.whole[row, j], close[j], curve[j], peak[j], shift, tight, centre, narrow, wide, heights,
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
        _trade_own(products, k, record, signs, table, load, linked, partners, curve, law, root, size, per, effect, node, moved, way, chances, along, shares, times)
    for number in range(numbers):
        for j in range(members):
            found = 0.0
            for m in range(count):
                found += rates[number, m] * np.float64(seen[j, 0, m]) + stretches[number, m] * np.float64(seen[j, 1, m])
            for p in range(starts[j], starts[j + 1]):
                found += np.float64(own.slopes[number, p]) * np.float64(seen_wide[p - starts[0]])
            sums[summed + number, j] = found


@compiled(parallel=True, nogil=True, error_model="numpy")
def draw(chains, number, products, record, signs, tables, among, loads, lanes, left, linked, ends, partners, laws, own, owner, covered, sizes, squares, noise, before, passes, keys, effect, steps, found):
    """``before`` and ``passes`` Gibbs passes of each of the ``chains`` over a piece, trades after each, under the law of the chain's ``owner`` with its ``sizes`` added to all log
    variances: ``effect`` [chains, members] in place, the ``steps`` from what stands there, and in ``found`` [chains, ``SUMS`` and then the law's numbers, members]
    the sums of the ``passes``. ``loads`` with their ``lanes``, what is ``left`` (``_loads``) and who may trade (``links``) are by set of people's weights and covariates, and ``covered`` [traits] says
    which is a trait's. ``among`` [sets]: which of the ``tables`` [sets of weights, members, members filled up to whole ``STRETCH``] is that of its weights. ``own``: the likelihoods of the yes/no traits' records. ``keys`` [chains, 2] and the
    ``number`` of the piece decide the random numbers."""
    members, sets, blocks = record.shape[0], lanes.shape[0], -(-record.shape[0] // BLOCK)
    close, mates = np.empty((sets, members, BLOCK), dtype=np.float32), np.empty((sets, members), dtype=np.int64)
    for one in numba.prange(sets * blocks):
        s, first = np.int64(one) // blocks, np.int64(one) % blocks * BLOCK
        _close(tables[among[s]], loads[s], lanes[s], first, close[s, first : min(first + BLOCK, members)])
        for j in range(first, min(first + BLOCK, members)):
            mates[s, j] = _partner_count(partners[s, j])
    for one in numba.prange(chains.shape[0]):
        k = chains[one]
        t, mixed = owner[k], np.empty(2, dtype=np.uint64)
        s = covered[t]
        # The piece's own sequence: its ``number``-th two words of the one that the chain's keys name.
        random_bits(mixed, keys[k, 0] + np.uint64(2 * number) * (keys[k, 1] | np.uint64(1)), keys[k, 1] | np.uint64(1))
        table, load, able = tables[among[s]], loads[s], linked[ends[s] : ends[s + 1]]
        mine, sums = effect[k], found[k]
        if own.which[t] < 0:
            _passes(
                table, close[s], load, lanes[s], able, mates[s], partners[s], laws, t, sizes[k], squares[k], noise[k], left[s], record, signs, products, k, before, passes, mixed[0], mixed[1] | np.uint64(1), mine, sums,
            )
        else:
            np.random.seed(np.int64(mixed[0] >> np.uint64(32)))
            count, root = laws.counts[t], signs * np.sqrt(squares[k] / left[s])
            moved, way = np.zeros(table.shape[1], dtype=np.float32), np.zeros(lanes[s], dtype=np.float32)
            sums[:] = 0.0
            _own_passes(
                products, k, record, signs, table, load, able, partners[s], squares[k], own, own.which[t], sizes[k], laws.rates[t, :, :count], laws.stretches[t, :, :count], before, passes, root, mine, moved, way, sums,
            )
        for j in range(members):
            steps[k, j] = np.float64(mine[j]) - steps[k, j]


@compiled(nogil=True)
def _mark(table, least, partners):
    """Sets bit i of row j of ``partners`` [members, words] where the ``table`` links the two."""
    for j in range(table.shape[0]):
        for i in range(table.shape[0]):
            if i != j and abs(np.int64(table[j, i])) > least:
                partners[j, i // WORD] |= np.uint64(1) << np.uint64(i % WORD)


def links(tables: Iterable[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Who may trade places in a piece, by each of its ``tables`` of correlations: the members that have a partner, one table's after the other's, where each table's begin,
    and each member's partners [tables, members, words], bit i for member i. A row takes the same whoever is linked, so a fit knows it before it has a table; one for a longer
    stretch than the piece would only have more words."""
    linked, partners = list[np.ndarray](), list[np.ndarray]()
    for table in tables:
        partners.append(np.zeros((table.shape[0], -(-table.shape[0] // WORD)), dtype=np.uint64))
        _mark(table, int(LINKED / _UNIT), partners[-1])
        linked.append(np.flatnonzero(partners[-1].any(axis=1)))
    return np.concatenate(linked), np.cumsum([0, *map(len, linked)]), np.stack(partners)
