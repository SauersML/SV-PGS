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
from sv_pgs.lanes import LANES, STATE, at_most, begin, every, larger, largest, read, smaller, square_root, uniform, where, write
from sv_pgs.exponentials import WIDEST, exponential, growth, logarithm, normal
from sv_pgs.host_kernels import launch
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.piece_sweeps import _UNIT, _add_row, _largest, _nodes
from sv_pgs.yes_no_terms import BEYOND, CURVE, NARROW, Terms, _end, _gain, _leans, _lost_over, _peak, _points, _scale, _wide_masses, in_units

SUMS = ("mean", "square of the mean", "variance", "shift")
"""What the sums of a set are over its chains' passes over a member: of the conditional law's mean, its square, the variance and the shift h."""

# Which trades are proposed. The chains have the same posterior with any value; it changes how soon they cross between linked records.
LINKED = 0.3
"""Members with a correlation above this, beside the covariates, may trade places."""

NO_EFFECT = float(np.log(np.finfo(np.float64).tiny))
"""The log variance of a record without an effect. Its draws are 0 in the chains' single precision, and no other record trades effects with it."""

WORD = np.iinfo(np.uint64).bits
"""A member's partners are bits, so many to a word (``links``)."""

_TERMS = ("level", "loss", "share", "root")
"""What a member's laws take of each node, in single precision: the ``share`` of 1 / omega that is its variance once it is seen (``piece_sweeps._nodes``), the ``loss``
1 - share, less the member's least, and its weight at a shift of 0 as the ``root`` times the exponential of the ``level``, which counts from the member's largest."""

KINDS = len(_TERMS)

_FLAT = 1e-4
"""So many expected cases or controls among a record's carriers say nothing of its effect any more."""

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


@compiled(nogil=True, error_model="numpy")
def _aside(slope, size, curve):
    """How far from the reference a record's log odds are, in its unit of this ``size``, where the people's log likelihood has the ``slope`` along it: there its ``curve`` has that slope too."""
    pull, bend, share, square = curve
    return _leans(pull - slope / size, bend, share, square, _FLAT)


@compiled(parallel=True, nogil=True, error_model="numpy")
def _own_reach(products, slopes_there, record, signs, rows, less, squares, effect, curve, units, gains, reach):
    """For each chain of a yes/no trait: how much each member's likelihood can win [chains, members], and how far from no effect any has its peak, beside what the others are now or without them."""
    for one in numba.prange(rows.shape[0]):
        k = np.int64(one)
        row, far = rows[k], 0.0
        for j in range(record.shape[0]):
            gains[k, j] = 0.0
            if row >= 0 and squares[row, j] > 0.0:
                pull, bend, share, square = curve[row, :, j]
                size, per, peak = units[row, :, j]
                slope = signs[j] * np.float64(slopes_there[record[j], k])
                shift = _aside(slope, size, curve[row, :, j]) + (slope - signs[j] * products[record[j], k]) * per - np.float64(effect[k, j]) * size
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


def _tasks(chains: np.ndarray, row: np.ndarray) -> np.ndarray:
    """These ``chains`` as the processors take them [tasks, 8], the rest of a task -1: eight of a yes/no trait at once, whose ``row`` is 0 or more, and a measured trait's each by itself. Which go together is the same
    whatever other traits there are, and so are a chain's draws."""
    alone = [np.pad([chain], (0, LANES - 1), constant_values=-1) for chain in chains[row[chains] < 0].tolist()]
    own = [chains[row[chains] == trait] for trait in np.unique(row[chains]) if trait >= 0]
    return np.stack(alone + [np.pad(its[first : first + LANES], (0, max(first + LANES - its.size, 0)), constant_values=-1) for its in own for first in range(0, its.size, LANES)])


def shared_by_chains(terms, squares, laws, owner, sizes, products, slopes_there, record, signs, effect) -> Iterator[tuple[np.ndarray, Likelihoods]]:
    """All chains in lots, the ``_tasks`` of each lot with the ``Likelihoods`` they need, before any of them moves. ``terms`` {trait: [``OWN_TERMS``, members]} are those of the yes/no traits, by the place of a trait's law in
    ``laws``, and ``slopes_there`` is as in ``draw``. A member has the more points the further a chain stands from where its likelihood has the peak. So a lot has as many of the traits as there is memory for, at least one, whose points are its own: which
    ones move together changes no draw. A lot's arrays have to be let go before the next is asked for."""
    if not terms:
        yield _tasks(np.arange(owner.size), np.full(owner.size, -1)), all_measured(laws.counts.shape[0], record.shape[0])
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
    launch(_own_reach, products, slopes_there, record, signs, row, less, square, effect, curve, units, gains, reach)
    own = _own_of(rows, largest, curve, units, int(laws.counts[traits].max()))
    launch(_own_laws, laws, traits, largest, units, np.stack([gains[row == one].max(axis=0) for one in range(traits.size)]), own.law, own.close, own.whole, ends)
    points = [_points(float(reach[row == one].max()), float(ends[one].max())) for one in range(traits.size)]
    halves = np.stack([np.minimum(np.searchsorted(far, out), far.size - 1) for (far, _apart), out in zip(points, ends)])
    middles = np.array([-(-far.size // LANES) * LANES for far, _apart in points])
    outwards = [np.pad(far, (0, middle - far.size), mode="edge") for (far, _apart), middle in zip(points, middles)]
    line = np.concatenate([way for far in outwards for way in (-far[-1:], -far[:0:-1], far)])
    apart = np.concatenate([np.pad(way, (middle, middle - way.size)) for (_far, way), middle in zip(points, middles)])
    counts = np.where(own.whole > -np.inf, 2 * LANES * (halves // LANES + 1), 0)
    of_row, longest, tasks = counts.sum(axis=1), counts.max(axis=1), -(-np.bincount(row[row >= 0], minlength=traits.size) // LANES)
    own = own._replace(line=line.astype(np.float32), middle=2 * np.cumsum(middles) - middles)
    # A processor holds, for one member at a time, what ``_weigh_own`` fills for eight chains.
    standing, single, first = sum(part.nbytes for part in own) + gains.nbytes + line.nbytes + apart.nbytes, np.dtype(np.float32).itemsize, 0
    while first < traits.size:
        together, on_processor = np.cumsum(of_row[first:]), LANES * np.maximum.accumulate(longest[first:])
        needed = standing + single * ((1 + numbers) * together + np.minimum(np.cumsum(tasks[first:]), numba.get_num_threads()) * on_processor)
        count = traits.size - first if broker is None else max(int(np.searchsorted(needed, broker.reclaimable(HOST), side="right")), 1)
        lot, total = np.arange(first, first + count), int(together[count - 1])
        starts = np.zeros((traits.size, members + 1), dtype=np.int64)
        starts[lot, 1:] = np.cumsum(counts[lot]).reshape(count, members)
        starts[lot, 0] = together[:count] - of_row[lot]
        reason = f"the points at which a piece's effects on yes/no traits are weighed, up to {int(longest[lot].max())} a record"
        with nullcontext() if broker is None else broker.reserve(HOST, int(needed[count - 1]), reason):
            filled = own._replace(starts=starts, mass=np.empty(total, dtype=np.float32), slopes=np.zeros((numbers, total), dtype=np.float32))
            launch(_own_masses, laws, traits, filled, lot, halves, line, apart, filled.mass, filled.slopes)
            yield _tasks(np.flatnonzero((row >= first) & (row < first + count) | (row < 0) & (first == 0)), row), filled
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


_OF_MEMBER = ("pull", "bend", "share", "scale", "square over bend", "square", "no effect", "an effect of 1", "a product of 1 with the residual", "the likelihood's peak")
"""What a visit takes of a yes/no trait's member, in the units of a chain of its largest size: its curve, its curve's ``_scale``, and in ``no effect`` where the parabola about the reference has its peak."""


def own_numbers(nodes: int, numbers: int) -> int:
    """The numbers in single precision that a processor holds of each member while it draws eight chains of a yes/no trait (``_own_passes``), whose law has so many ``nodes`` and is made of ``numbers``."""
    return len(_OF_MEMBER) + len(_OF_LAW) * nodes + LANES * max(len(("product", "effect", "node", "moved", "parabola's peak")), len(SUMS) + numbers)


@compiled(nogil=True, error_model="numpy")
def _told(curve, units, law):
    """``_OF_MEMBER`` and ``_OF_LAW`` of each member in single precision [members, ...], from a row of ``Likelihoods``. In place of the law's variances stands 1 over them."""
    members, most = curve.shape[1], np.float64(np.finfo(np.float32).max)
    of_member, of_law = np.empty((members, len(_OF_MEMBER)), dtype=np.float32), np.empty(law.shape, dtype=np.float32)
    for j in range(members):
        here, (pull, bend, share, square) = of_member[j], curve[:, j]
        here[0], here[1], here[2], here[3], here[4], here[5], here[6] = pull, bend, share, _scale(bend, share, square), square / bend, square, pull / square
        here[7], here[8], here[9] = units[:, j]
        for m in range(law.shape[2]):
            of_law[j, 0, m], of_law[j, 1, m], of_law[j, 2, m] = law[j, 0, m], min(1.0 / law[j, 1, m], most), law[j, 2, m]
    return of_member, of_law


@compiled(nogil=True, error_model="numpy")
def _own_pull(j, products, root, load, moved, way):
    """``_pull`` for eight chains, whose ``products`` have the members' signs."""
    along = every(np.float32(0.0))
    for c in range(way.shape[0] // LANES):
        along = along + load[j, c] * read(way, LANES * c)
    return read(products, LANES * j) - root[j] * (read(moved, LANES * j) - along)


@compiled(nogil=True, error_model="numpy")
def _own_step(j, step, root, table, load, moved, way, row):
    """``_step`` for eight chains. ``row`` [members] is filled here: a register takes one number of single precision for all lanes at no cost, and a whole number not."""
    size = root[j] * step
    by = size * _UNIT
    for i in range(row.shape[0]):
        row[i] = np.float32(table[j, i])
    for i in range(row.shape[0]):
        write(moved, LANES * i, read(moved, LANES * i) + by * row[i])
    for c in range(way.shape[0] // LANES):
        write(way, LANES * c, read(way, LANES * c) + size * load[j, c])


@compiled(nogil=True, error_model="numpy")
def _reached(line, mass, first, last, shift, pull, bend, share, scale, base, heights, most):
    """The log weights of the points from ``first`` to ``last`` go into ``heights``: the likelihood there against that of no effect, the ``base``, and the law's mass. The largest so far."""
    for p in range(first, last):
        height = line[p] * pull - scale * _lost_over(bend * (line[p] + shift), share) - base + mass[p]
        write(heights, LANES * p, height)
        most = larger(most, height)
    return most


@compiled(nogil=True, error_model="numpy")
def _weigh_own(line, mass, whole, close, here, less, shift, tight, centre, narrow, heights):
    """The weights of a yes/no trait's nodes and points for eight chains, each in its own unit, which is ``less`` than ``here`` says. In ``narrow`` and ``heights`` each has its weight and those of all
    before it, first the narrow nodes and then the points of the ``line``: which of these have any, the sum of all, the effect's mean and the likelihood's slope at no effect and how it bends there. Under a narrow node an effect has ``tight`` times the node's variance about its ``centre``.

    The points are taken in blocks, from no effect and the likelihood's peaks outwards. Beyond them the likelihood only falls: where it, times all of the law's mass, is ``_NOTHING`` beside the largest weight, nothing
    further out counts. The first block has the points next to all of them and eight more on either side, which nearly every visit needs."""
    one, half, middle, none = np.float32(1.0), np.float32(0.5), line.shape[0] // 2, every(np.float32(0.0))
    pull, bend, share, scale = here[0] * less, here[1] * less, here[2], here[3]
    growing = growth(smaller(bend * shift, WIDEST))
    chance = one + share * growing
    steep, bent = pull - here[4] * less * growing / chance, here[5] * less * less * (one + growing) / (chance * chance)
    most, first, last = every(np.float32(-np.inf)), middle, middle
    for node in range(close.shape[1]):
        sharp = one / (one + close[1, node] * bent)
        at = close[1, node] * sharp * steep
        height = close[0, node] + half * steep * at
        write(tight, LANES * node, sharp)
        write(centre, LANES * node, at)
        write(narrow, LANES * node, height)
        most = larger(most, height)
    if middle:
        end, away = line.shape[0], here[9] / less - shift
        right, left = largest(away), largest(none - away)
        high = middle + np.searchsorted(line[middle:], right) if right > 0.0 else middle
        low = middle - np.searchsorted(line[middle:], left) if left > 0.0 else middle
        first, last = max(min(max(low, 0) // LANES * LANES, middle - LANES) - LANES, 0), min(min(high, end - 1) // LANES * LANES + 2 * LANES, end)
        base = none - scale * _lost_over(bend * shift, share)
        most = _reached(line, mass, first, last, shift, pull, bend, share, scale, base, heights, most)
        while last < end and largest(read(heights, LANES * (last - 1)) - most) - mass[last - 1] + whole > _NOTHING:
            most = _reached(line, mass, last, last + LANES, shift, pull, bend, share, scale, base, heights, most)
            last += LANES
        while first > 0 and largest(read(heights, LANES * first) - most) - mass[first] + whole > _NOTHING:
            most = _reached(line, mass, first - LANES, first, shift, pull, bend, share, scale, base, heights, most)
            first -= LANES
    total = mean = none
    for node in range(close.shape[1]):
        weight = exponential(read(narrow, LANES * node) - most) * square_root(read(tight, LANES * node))
        total, mean = total + weight, mean + weight * read(centre, LANES * node)
        write(narrow, LANES * node, total)
    for p in range(first, last):
        weight = exponential(read(heights, LANES * p) - most)
        total, mean = total + weight, mean + weight * line[p]
        write(heights, LANES * p, total)
    return first, last, total, mean / total, steep, bent


@compiled(nogil=True, error_model="numpy")
def _own_draw(line, close, first, last, total, tight, centre, narrow, heights, state, places):
    """An effect drawn for each chain, whose narrow node goes into ``places`` [2, 8], -1 for none.

    A node or point is taken where the sum of the weights first goes beyond a uniform number's part of all. So one whose weight rounding hides in the sum is never taken; and as a number of single precision times one
    below 1 is always less than itself, there is always one."""
    nodes, target, place = close.shape[1], uniform(state) * total, every(np.float32(0.0))
    for node in range(nodes):
        place = place + at_most(read(narrow, LANES * node), target)
    for p in range(first, last):
        place = place + at_most(read(heights, LANES * p), target)
    write(places, 0, place)
    write(places, LANES, normal(uniform(state), uniform(state)))
    for lane in range(LANES):
        at = np.int64(places[lane])
        if at < nodes:
            places[LANES + lane] = centre[LANES * at + lane] + np.sqrt(close[1, at] * tight[LANES * at + lane]) * places[LANES + lane]
        else:
            places[lane], places[LANES + lane] = np.float32(-1.0), line[first + at - nodes]
    return read(places, LANES)


@compiled(nogil=True, error_model="numpy")
def _own_spread(line, close, first, last, mean, tight, centre, narrow, heights):
    """The effects' variances times the sum of all weights. ``narrow`` and ``heights`` have the weights alone afterwards."""
    spread = before = every(np.float32(0.0))
    for node in range(close.shape[1]):
        reached, away = read(narrow, LANES * node), read(centre, LANES * node) - mean
        weight, before = reached - before, reached
        spread = spread + weight * (away * away + close[1, node] * read(tight, LANES * node))
        write(narrow, LANES * node, weight)
    for p in range(first, last):
        reached, away = read(heights, LANES * p), line[p] - mean
        weight, before = reached - before, reached
        spread = spread + weight * (away * away)
        write(heights, LANES * p, weight)
    return spread


@compiled(nogil=True, error_model="numpy")
def _own_slope(rates, stretches, slopes, first, last, tight, centre, steep, narrow, heights):
    """How the log evidence changes with one of the law's numbers, times the sum of all weights: by the ``rates`` and ``stretches`` of the narrow nodes, and the ``slopes`` of the points' masses."""
    one, half, found = np.float32(1.0), np.float32(0.5), every(np.float32(0.0))
    for node in range(rates.shape[0]):
        leaning = read(tight, LANES * node) * (one + steep * read(centre, LANES * node)) - one
        found = found + read(narrow, LANES * node) * (rates[node] + half * stretches[node] * leaning)
    for p in range(first, last):
        found = found + read(heights, LANES * p) * slopes[p]
    return found


@compiled(nogil=True, error_model="numpy")
def _lies(far, law, close, state):
    """Whether each of the effects ``far`` lies under a narrow node, 0, or under a wide one, -1: drawn by what the member's ``law`` (``_law_at``) has there under either."""
    half, most, narrow, wide = np.float32(0.5) * far * far, every(np.float32(-np.inf)), every(np.float32(0.0)), every(np.float32(0.0))
    for m in range(law.shape[1]):
        most = larger(most, law[2, m] - half * law[1, m])
    for m in range(law.shape[1]):
        weight = exponential(law[2, m] - half * law[1, m] - most)
        if close[0, m] == -np.inf:
            wide = wide + weight
        else:
            narrow = narrow + weight
    return where(uniform(state) * (narrow + wide), narrow, every(np.float32(-1.0)), every(np.float32(0.0)))


@compiled(nogil=True, error_model="numpy")
def _risen(far, node, here, less, shift, steep, bent):
    """How much more likely than no effect the effects ``far`` are by what a visit draws them from: across a narrow ``node`` that is a parabola, and under the wide ones, below 0, the member's curve."""
    none = every(np.float32(0.0))
    close = far * (steep - np.float32(0.5) * bent * far)
    if not largest(none - node) > 0.0:
        return close
    bend = here[1] * less
    lost = _lost_over(bend * (far + shift), here[2]) - _lost_over(bend * shift, here[2])
    return where(none, node, far * (here[0] * less) - here[3] * lost, close)


@compiled(nogil=True, error_model="numpy")
def _law_at(far, node, law, close, places):
    """The log density of a member's ``law`` [``_OF_LAW``, nodes], with 1 over the variances, at the effects ``far``, each under its ``node`` or, below 0, under all wide ones together. ``places`` [2, 8] is
    filled here."""
    half, none = np.float32(0.5) * far * far, every(np.float32(0.0))
    write(places, 0, node)
    wide = False
    for lane in range(LANES):
        m = np.int64(places[lane])
        wide |= m < 0
        places[lane], places[LANES + lane] = (law[2, m], law[1, m]) if m >= 0 else (np.float32(0.0), np.float32(0.0))
    narrow = read(places, 0) - half * read(places, LANES)
    if not wide:
        return narrow
    most, total = every(np.float32(-np.inf)), none
    for m in range(law.shape[1]):
        if close[0, m] == -np.inf:
            most = larger(most, law[2, m] - half * law[1, m])
    for m in range(law.shape[1]):
        if close[0, m] == -np.inf:
            total = total + exponential(law[2, m] - half * law[1, m] - most)
    return where(none, node, most + logarithm(total - np.float32(1.0)), narrow)


@compiled(nogil=True, error_model="numpy")
def _traded(own, other, less, shift_j, shift_i, link_j, link_i, far_j, far_i, new_j, new_i):
    """What the log likelihood gains where two linked effects go from ``far_j`` and ``far_i`` to ``new_j`` and ``new_i``, each in its own unit: one first and then the other, the mean of the two orders. A ``shift`` is where
    each is without the other, which adds its effect times the ``link`` of the one it shifts. ``own`` and ``other`` [``_OF_MEMBER``] are what is told of the two."""
    gained = less * ((new_j - far_j) * own[0] + (new_i - far_i) * other[0])
    for of, shift, link, far, new, beside, besides in ((own, shift_j, link_j, far_j, new_j, far_i, new_i), (other, shift_i, link_i, far_i, new_i, far_j, new_j)):
        bend, share, held, now = of[1] * less, of[2], shift + link * beside, shift + link * besides
        first = _lost_over(bend * (shift + new), share) - _lost_over(bend * (shift + far), share)
        second = (_lost_over(bend * (now + new), share) - _lost_over(bend * now, share)) - (_lost_over(bend * (held + far), share) - _lost_over(bend * held, share))
        gained = gained - np.float32(0.5) * of[3] * (first + second)
    return gained


@compiled(nogil=True, error_model="numpy")
def _trade_own(products, tops, table, load, linked, partners, of_member, law, close, root, less, effect, node, moved, way, row, state, places):
    """``_trade`` for eight chains of a yes/no trait, which all propose the same two members, but each has its own effects there and decides for itself, also by chance whether it takes part in the ``first`` proposal. The densities are those of the effects under their narrow nodes,
    or under all wide ones together. Two effects stay where they are if both lie under narrow nodes, where a trade moves nothing that a visit doesn't, or if one's node is narrow for one of the two members and not
    for the other. The same goes for the way back. What the likelihood gains by those that are taken comes back."""
    gained = every(np.float32(0.0))
    none, half = every(np.float32(0.0)), every(np.float32(0.5))
    first = at_most(uniform(state), half)
    for proposal in range(linked.shape[0]):
        write(places, 0, uniform(state))
        j = linked[np.int64(places[0] * np.float32(linked.shape[0]))]
        i, accepting = _partner(partners[j], np.int64(places[1] * np.float32(_partner_count(partners[j])))), logarithm(none - uniform(state))
        a, b, may = read(node, LANES * j), read(node, LANES * i), False
        for lane in range(LANES):
            of_j, of_i = np.int64(node[LANES * j + lane]), np.int64(node[LANES * i + lane])
            free = (of_j < 0 or of_i < 0) and (of_j < 0 or close[i, 0, of_j] > -np.inf) and (of_i < 0 or close[j, 0, of_i] > -np.inf)
            places[lane] = np.float32(free)
            may |= free
        if not may:
            continue
        free, own, other = read(places, 0), of_member[j], of_member[i]
        link = root[i] * root[j] * (np.float32(table[j, i]) * _UNIT - _along(load[j], load[i, : way.shape[0] // LANES]))
        sign, link_j, link_i = np.float32(1.0 if link > 0.0 else -1.0), np.float32(link * own[8] / other[7]), np.float32(link * other[8] / own[7])
        held_j, held_i = read(effect, LANES * j), read(effect, LANES * i)
        to_j, to_i = sign * held_i, sign * held_j
        far_j, far_i, new_j, new_i = held_j * own[7] / less, held_i * other[7] / less, to_j * own[7] / less, to_i * other[7] / less
        shift_j = (read(tops, LANES * j) - _own_pull(j, products, root, load, moved, way) * own[8]) / less - far_j - link_j * far_i
        shift_i = (read(tops, LANES * i) - _own_pull(i, products, root, load, moved, way) * other[8]) / less - far_i - link_i * far_j
        won = _traded(own, other, less, shift_j, shift_i, link_j, link_i, far_j, far_i, new_j, new_i)
        change = won + _law_at(new_j, b, law[j], close[j], places) + _law_at(new_i, a, law[i], close[i], places)
        change = change - _law_at(far_j, a, law[j], close[j], places) - _law_at(far_i, b, law[i], close[i], places)
        taken = at_most(accepting, change) * free
        if proposal == 0:
            taken = taken * first
        if largest(taken) > 0.0:
            to_j, to_i = where(taken, none, to_j, held_j), where(taken, none, to_i, held_i)
            write(effect, LANES * j, to_j)
            write(effect, LANES * i, to_i)
            write(node, LANES * j, where(taken, none, b, a))
            write(node, LANES * i, where(taken, none, a, b))
            _own_step(j, to_j - held_j, root, table, load, moved, way, row)
            _own_step(i, to_i - held_i, root, table, load, moved, way, row)
            gained = gained + where(taken, none, won, none)
    return gained


@compiled(nogil=True, error_model="numpy")
def _own_passes(chains, products, slopes_there, record, signs, table, load, lanes, linked, partners, squares, own, row, count, sizes, passes, root, keys, effect, steps, risen):
    """The passes of eight chains of a yes/no trait at once, ``draw``'s for a measured one: those of its row ``row`` in ``own``. Where it has fewer ``chains`` left, the places of -1 go along with the first and are let go.

    What they draw from is written about a place near the chain (``lead``), where the people's log likelihood has the slopes ``slopes_there`` in the records, and goes on from it with the weights of others. So it is a
    proposal, and the people's own likelihood takes it or leaves it. ``risen`` is how much the written one has gained along the way, step by step: the law takes part in every step there and back alike and falls out. The way
    back is as likely as the way there, for the passes come in pairs, from the first member to the last and back, with trades between them.

    An effect lies under one of the narrow nodes, ``node``, or at a point of all wide ones together, -1. Every array has eight lanes beside each other for what it is told of, a member, a node or a point."""
    single = np.float32
    members, nodes = record.shape[0], -(-count // LANES) * LANES
    units, close, starts, middle, longest = own.units[row], own.close[row][:, :, :nodes], own.starts[row], own.middle[row], 0
    of_member, law = _told(own.curve[row], units, own.law[row, :, :, :count])
    for j in range(members):
        longest = max(longest, starts[j + 1] - starts[j])
    own_products, held, node, moved = np.empty(members * LANES, dtype=single), np.empty(members * LANES, dtype=single), np.empty(members * LANES, dtype=single), np.zeros(members * LANES, dtype=single)
    tops, way, whole_row = np.empty(members * LANES, dtype=single), np.zeros(lanes * LANES, dtype=single), np.empty(members, dtype=single)
    state, each, key = np.empty(STATE, dtype=np.uint32), np.empty(LANES, dtype=single), np.empty(LANES, dtype=np.int64)
    for lane in range(LANES):
        k = chains[lane] if chains[lane] >= 0 else chains[0]
        each[lane], key[lane] = np.exp(0.5 * (sizes[k] - own.largest[row])), keys[k]
        for j in range(members):
            slope = signs[j] * np.float64(slopes_there[record[j], k])
            own_products[LANES * j + lane], held[LANES * j + lane] = signs[j] * products[record[j], k], effect[k, j]
            tops[LANES * j + lane] = _aside(slope, units[0, j], own.curve[row, :, j]) + slope * units[1, j]
    begin(key, state)
    tight, centre, narrow, heights = np.empty(nodes * LANES, dtype=single), np.empty(nodes * LANES, dtype=single), np.empty(nodes * LANES, dtype=single), np.empty(longest * LANES, dtype=single)
    places, root_here, less, gained = np.empty(2 * LANES, dtype=single), root.astype(single), read(each, 0), np.zeros(LANES)
    for j in range(members):
        write(node, LANES * j, _lies(read(held, LANES * j) * of_member[j, 7] / less, law[j], close[j], state))
    for turn in range(passes):
        rose = every(single(0.0))
        for place in range(members):
            j = place if turn % 2 == 0 else members - 1 - place
            here, was, reach = of_member[j], read(held, LANES * j), (starts[j + 1] - starts[j]) // 2
            shift = (read(tops, LANES * j) - _own_pull(j, own_products, root_here, load, moved, way) * here[8] - was * here[7]) / less if squares[j] > 0.0 else every(single(0.0))
            line = own.line[middle - reach : middle + reach]
            first, last, total, _mean, steep, bent = _weigh_own(line, own.mass[starts[j] : starts[j + 1]], own.whole[row, j], close[j], here, less, shift, tight, centre, narrow, heights)
            new, far = _own_draw(line, close[j], first, last, total, tight, centre, narrow, heights, state, places), was * here[7] / less
            under = read(places, 0)
            rose = rose + (_risen(new, under, here, less, shift, steep, bent) - _risen(far, read(node, LANES * j), here, less, shift, steep, bent))
            new = new * less / here[7]
            write(node, LANES * j, under)
            write(held, LANES * j, new)
            _own_step(j, new - was, root_here, table, load, moved, way, whole_row)
        if turn < passes - 1:
            rose = rose + _trade_own(own_products, tops, table, load, linked, partners, of_member, law, close, root_here, less, held, node, moved, way, whole_row, state, places)
        write(places, 0, rose)
        for lane in range(LANES):
            gained[lane] += places[lane]
    for lane in range(LANES):
        k = chains[lane]
        if k >= 0:
            risen[k] = gained[lane]
            for j in range(members):
                effect[k, j] = held[LANES * j + lane]
                steps[k, j] = np.float64(effect[k, j]) - steps[k, j]


@compiled(nogil=True, error_model="numpy")
def _own_look(chains, slopes_there, record, signs, squares, own, row, sizes, rates, stretches, effect, found):
    """What a visit to each member would find where eight chains of a yes/no trait stand, all others in their places: ``found`` as ``draw`` has it, of one visit. ``slopes_there`` are those of the people's log likelihood at that
    very place. So nothing in it goes by how a chain came there."""
    single = np.float32
    members, count, numbers = record.shape[0], rates.shape[1], rates.shape[0]
    nodes, summed = -(-count // LANES) * LANES, found.shape[1] - numbers
    units, close, starts, middle, longest = own.units[row], own.close[row][:, :, :nodes], own.starts[row], own.middle[row], 0
    of_member, _law = _told(own.curve[row], units, own.law[row, :, :, :count])
    for j in range(members):
        longest = max(longest, starts[j + 1] - starts[j])
    tight, centre, narrow, heights = np.empty(nodes * LANES, dtype=single), np.empty(nodes * LANES, dtype=single), np.empty(nodes * LANES, dtype=single), np.empty(longest * LANES, dtype=single)
    single_rates, single_stretches, values, each, at = rates.astype(single), stretches.astype(single), np.empty((found.shape[1], LANES), dtype=single), np.empty(LANES, dtype=single), np.empty(LANES, dtype=single)
    for lane in range(LANES):
        k = chains[lane] if chains[lane] >= 0 else chains[0]
        each[lane] = np.exp(0.5 * (sizes[k] - own.largest[row]))
    less = read(each, 0)
    for j in range(members):
        there, reach = slice(starts[j], starts[j + 1]), (starts[j + 1] - starts[j]) // 2
        for lane in range(LANES):
            k = chains[lane] if chains[lane] >= 0 else chains[0]
            slope, held = signs[j] * np.float64(slopes_there[record[j], k]), np.float64(effect[k, j])
            at[lane] = (_aside(slope, units[0, j], own.curve[row, :, j]) - held * units[0, j]) / each[lane] if squares[j] > 0.0 else 0.0
            values[3, lane] = slope + squares[j] * held
        line = own.line[middle - reach : middle + reach]
        first, last, total, mean, steep, _bent = _weigh_own(line, own.mass[there], own.whole[row, j], close[j], of_member[j], less, read(at, 0), tight, centre, narrow, heights)
        write(values[0], 0, mean)
        write(values[1], 0, mean * mean)
        write(values[2], 0, _own_spread(line, close[j], first, last, mean, tight, centre, narrow, heights) / total)
        for number in range(numbers):
            write(values[summed + number], 0, _own_slope(single_rates[number], single_stretches[number], own.slopes[number, there], first, last, tight, centre, steep, narrow, heights) / total)
        for lane in range(LANES):
            if chains[lane] >= 0:
                unit = np.float64(each[lane]) / units[0, j]
                for of in range(found.shape[1]):
                    found[chains[lane], of, j] = values[of, lane] * (unit if of == 0 else unit * unit if of < 3 else 1.0)


@compiled(parallel=True, nogil=True, error_model="numpy")
def look(tasks, slopes_there, record, signs, laws, own, owner, sizes, squares, effect, found):
    """``_own_look`` for the ``tasks`` of yes/no traits' chains."""
    for one in numba.prange(tasks.shape[0]):
        k = tasks[one, 0]
        t = owner[k]
        count = laws.counts[t]
        _own_look(tasks[one], slopes_there, record, signs, squares[k], own, own.which[t], sizes, laws.rates[t, :, :count], laws.stretches[t, :, :count], effect, found)


@compiled(parallel=True, nogil=True, error_model="numpy")
def lead(slopes_there, products, record, signs, tables, among, loads, lanes, left, owner, covered, squares, beyond):
    """The products of a yes/no trait's records with what is left of its people where each chain stands, ``products`` [records, chains], from those at the place that it is ``beyond`` [chains, members], ``slopes_there``: by the
    same table that the draws go by, so what a chain draws from is one density wherever in the piece it stands, the same on the way there and back."""
    for one in numba.prange(owner.shape[0]):
        k = np.int64(one)
        of, members = covered[owner[k]], record.shape[0]
        table, load, root = tables[among[of]], loads[of], signs * np.sqrt(squares[k] / left[of])
        moved, way = np.zeros(members, dtype=np.float32), np.zeros(lanes[of], dtype=np.float32)
        for j in range(members):
            if beyond[k, j] != 0.0:
                _step(j, np.float64(beyond[k, j]), root, table, load, moved, way)
        for j in range(members):
            products[record[j], k] = slopes_there[record[j], k] - signs[j] * root[j] * (moved[j] - _along(load[j], way))


@compiled(parallel=True, nogil=True, error_model="numpy")
def draw(tasks, products, slopes_there, record, signs, tables, among, loads, lanes, left, linked, ends, partners, laws, own, owner, covered, sizes, squares, noise, before, passes, keys, effect, steps, found, risen):
    """``before`` and ``passes`` Gibbs passes of the chains of each of the ``tasks`` [tasks, 8] (``_tasks``) over a piece, trades after each, under the law of the chain's ``owner`` with its ``sizes`` added to all log
    variances: ``effect`` [chains, members] in place, the ``steps`` from what stands there, and in ``found`` [chains, ``SUMS`` and then the law's numbers, members]
    the sums of the ``passes``, of measured traits alone; ``slopes_there`` and ``risen`` are ``_own_passes``'s. ``loads`` with their ``lanes``, what is ``left`` (``_loads``) and who may trade (``links``) are by set of people's weights and covariates, and ``covered`` [traits] says
    which is a trait's. ``among`` [sets]: which of the ``tables`` [sets of weights, members, members] is that of its weights. ``own``: the likelihoods of the yes/no traits' records."""
    numbers = laws.rates.shape[1]
    summed = found.shape[1] - numbers
    for one in numba.prange(tasks.shape[0]):
        k = tasks[one, 0]
        t, s, members = owner[k], noise[k], record.shape[0]
        table = tables[among[covered[t]]]
        count = laws.counts[t]
        load, root = loads[covered[t]], signs * np.sqrt(squares[k] / left[covered[t]])
        able, mates = linked[ends[covered[t]] : ends[covered[t] + 1]], partners[covered[t]]
        if own.which[t] >= 0:
            _own_passes(
                tasks[one], products, slopes_there, record, signs, table, load, lanes[covered[t]], able, mates, squares[k], own, own.which[t], count, sizes, passes, root, keys, effect, steps, risen,
            )
        else:
            np.random.seed(keys[k])
            mine, sums, moved, way = effect[k], found[k], np.zeros(members, dtype=np.float32), np.zeros(lanes[covered[t]], dtype=np.float32)
            classes, log_density, grid, acts, log_scale = laws.classes[t], laws.log_density[t], laws.grid[t], laws.acts[t], laws.log_scale[t] + sizes[k]
            acting, resting = np.log(laws.acting[t]), np.log1p(-laws.acting[t])
            sums[:] = 0.0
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
