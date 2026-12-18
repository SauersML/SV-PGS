"""A piece's records drawn anew in every chain: the compiled loops of ``piece_chains``.

A member's effect is drawn from its law given all others, its node summed over. The step comes off the others' products by the piece's table of correlations, less what the
covariates explain of them. A record's effect on a yes/no trait is drawn from the likelihood that it has by itself (``yes_no_terms``), at a noise of 1.

After every pass linked members may trade places: the effects of two records, with their nodes, or their negatives where the correlation is negative. Without that a chain
leaves an effect at the record that found it first. Which pair is proposed depends on the correlations beside the covariates alone, and a trade undoes itself, so it
is taken by the ratio of the posterior's densities."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from typing import NamedTuple

import numba
import numpy as np

from sv_pgs.compiled import compiled
from sv_pgs.exponentials import exponential
from sv_pgs.host_kernels import launch
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.piece_sweeps import _UNIT, _add_row, _largest, _nodes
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

# The single-precision numbers in the 256-bit registers of AVX2; it changes the time, and which of equal nodes a random number picks.
LANES = 8
"""The single-precision numbers that a processor takes at once: a member's nodes are filled up to whole ones."""

_TERMS = ("level", "loss", "share", "root")
"""What a member's laws take of each node, in single precision: the ``share`` of 1 / omega that is its variance once it is seen (``piece_sweeps._nodes``), the ``loss``
1 - share, less the member's least, and its weight at a shift of 0 as the ``root`` times the exponential of the ``level``, which counts from the member's largest."""

KINDS = len(_TERMS)

_LEAST = np.sqrt(np.finfo(np.float32).tiny)
"""A precision below this adds nothing to a node's own, so it counts as this one, and the shares stay numbers of single precision."""


@compiled(nogil=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _weigh(half, level, loss, share, root, weights):
    """The nodes' ``weights`` at a shift whose h^2 / (2 omega) is ``half``, their sum, and the mean and the variance of their shares. With the losses in the exponent, which are small where
    the shift is large, nothing large cancels. They count from the least: a record that a trait's people don't have is all losses of 1, and what rounding leaves of its h^2 / omega has
    no bound."""
    for node in range(level.shape[0]):
        weights[node] = level[node] - half * loss[node]
    peak = _largest(weights)
    total = centre = spread = np.float32(0.0)
    for node in range(level.shape[0]):
        weights[node] = exponential(weights[node] - peak) * root[node]
        total += weights[node]
        centre += weights[node] * share[node]
    middle = centre / total
    for node in range(level.shape[0]):
        away = share[node] - middle
        spread += weights[node] * away * away
    return np.float64(total), np.float64(middle), np.float64(spread / total)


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

    def at(self, members: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """What it says of these ``members``: the last three of ``Laws``."""
        if (self.acting is None) != (self.acts is None):
            raise ValueError("a law with chances to act needs the nodes that do, and the other way round")
        classes = np.zeros(members.size, dtype=np.uint8) if self.classes is None else self.classes[members]
        return classes, self.log_scale[members], np.ones(members.size) if self.acting is None else self.acting[members]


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
        if law.acts is not None:
            acts[trait, own] = law.acts
        if numbers:
            rates[trait][:, own], stretches[trait][:, own] = law.rates, law.stretches
    return log_density, grid, acts, rates, stretches, counts


@compiled(nogil=True, error_model="numpy")
def _lay_out(squares, log_scale, classes, log_density, grid, acts, acting, resting, count, noise, terms, least):
    """``terms`` [members, ``_TERMS``, nodes] at a noise, and the ``least`` loss of each member. Those behind the ``count`` nodes of the law have no weight."""
    # The rows of scratch that piece_sweeps._nodes names.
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


@compiled(nogil=True, error_model="numpy")
def _trade(
    products, k, record, signs, table, load, linked, partners, classes, squares, log_scale, log_density, grid, acts, acting, resting, noise, root, effect, node, moved, way,
):
    """As many proposals as members have a partner, or one fewer, by chance: two linked ones trade their effects and nodes. Two that are the same always do, so where nobody else is linked an even number in
    every pass would leave the effect at the one that found it first. Each takes the same random numbers whatever comes of it, so the draws that follow don't hang on records without an
    effect."""
    for _proposal in range(np.random.randint(2), linked.shape[0]):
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
    for _proposal in range(np.random.randint(2), linked.shape[0]):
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
def draw(chains, products, record, signs, tables, among, loads, lanes, left, linked, ends, partners, laws, own, owner, covered, sizes, squares, noise, before, passes, keys, effect, steps, found):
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
            node, nodes, least = np.zeros(members, dtype=np.int32), -(-count // LANES) * LANES, np.empty(members)
            terms, weights = np.empty((members, KINDS, nodes), dtype=np.float32), np.empty(nodes, dtype=np.float32)
            seen = np.zeros((members if numbers else 0, 2, nodes), dtype=np.float32)
            _lay_out(squares[k], log_scale, classes, log_density, grid, acts, acting, resting, count, s, terms, least)
            for turn in range(before + passes):
                for j in range(members):
                    held = np.float64(mine[j])
                    unit = 1.0 / max(squares[k, j] / s, _LEAST)
                    h = (_pull(j, k, products, record, signs, root, load, moved, way) + squares[k, j] * held) / s
                    pull = h * h * unit
                    total, middle, spread = _weigh(np.float32(0.5 * pull), terms[j, 0], terms[j, 1], terms[j, 2], terms[j, 3], weights)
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


@compiled(parallel=True, nogil=True)
def _link(table, load, per_left, least, partners):
    """``links``' marks: bit i of row j of ``partners`` [members, words] where the correlation of the two beside the covariates, rounded as a card keeps it, is more than ``least`` of ``_UNIT``."""
    for j in numba.prange(table.shape[0]):
        for i in range(table.shape[0]):
            along = 0.0
            for direction in range(load.shape[1]):
                along += load[j, direction] * load[i, direction]
            beside = (table[j, i] * _UNIT - along) * per_left[j] * per_left[i]
            if i != j and abs(np.rint(min(max(beside, -1.0), 1.0) / _UNIT)) > least:
                partners[j, i // WORD] |= np.uint64(1) << np.uint64(i % WORD)


def links(table: np.ndarray, load: np.ndarray, left: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Who may trade places in a piece, by its ``table`` of correlations without what the covariates explain of each, which follows from the members' ``load`` along them and what is ``left`` of the
    members: those that have a partner, and each member's partners [members, words], bit i for member i. Of whom nothing is left is linked to nobody. A row takes the same whoever is linked, so a fit
    knows it before it has a table; one for a longer stretch than the piece would only have more words."""
    partners = np.zeros((table.shape[0], -(-table.shape[0] // WORD)), dtype=np.uint64)
    launch(_link, table, load.astype(np.float64), np.where(left > _UNIT, 1.0 / np.sqrt(left), 0.0), int(LINKED / _UNIT), partners)
    return np.flatnonzero(partners.any(axis=1)), partners
