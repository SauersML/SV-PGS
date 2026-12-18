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
from sv_pgs.lanes import LANES, STATE, ahead, at_most, begin, every, larger, largest, last, reached, read, read_whole, size_of, smaller, square_root, total, uniform, upwards, where, write
from sv_pgs.exponentials import WIDEST, exponential, growth, logarithm, normal
from sv_pgs.host_kernels import all_workers, launch
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.piece_sweeps import _UNIT, _add_row
from sv_pgs.yes_no_terms import BEYOND, CURVE, NARROW, Terms, _end, _gain, _lost_over, _peak, _points, _scale, _wide_masses, in_units

SUMS = ("mean", "square of the mean", "variance", "shift")
"""What the sums of a set are over its chains' passes over a member: of the conditional law's mean, its square, the variance and the shift h."""

# Which trades are proposed. The chains have the same posterior with any value; it changes how soon they cross between linked records.
LINKED = 0.3
"""Members with a correlation above this, beside the covariates, may trade places."""

NO_EFFECT = float(np.log(np.finfo(np.float64).tiny))
"""The log variance of a record without an effect. Its draws are 0 in the chains' single precision, and no other record trades effects with it."""

WORD = np.iinfo(np.uint64).bits
"""A member's partners are bits, so many to a word (``links``)."""

KEY = np.iinfo(np.uint32).bits
"""A chain's key at a piece has so many bits (``draw``)."""

_TERMS = ("level", "loss", "share")
"""What a member's laws take of each node, in single precision: the ``share`` of 1 / omega that is its variance once it is seen, the ``loss`` 1 - share, less the least of the member's nodes that count, and as
the ``level`` the log of its weight at a shift of 0, less the largest."""

KINDS = len(_TERMS)

_LEAST = np.sqrt(np.finfo(np.float32).tiny)
"""A precision below this adds nothing to a node's own, so it counts as this one, and the shares stay numbers of single precision."""

_FAINT = -WIDEST
"""A node whose log weight is this far below the largest at a shift of 0 counts as none: a share of 2e-35 of the records. The node that loses least has at least this log weight at any shift, so no visit has to look for the
largest before it takes the exponentials."""

STRETCH = 8 * LANES
"""The members whose products are moved together, eight registers of them: as many as wait for each other no longer than their steps take."""

# As many rows of a table as the nearest cache takes beside a stretch of what they move. It changes the time, and what rounding leaves.
BLOCK = STRETCH // 2
"""So many members in a row have their steps taken off the later ones' products together: a number that is loaded once takes ``BLOCK`` steps, and the table comes in line by line.

The table is symmetric, and larger than a processor's own cache. So of a block's rows only what lies behind the block is read, once for both ways: the steps that the later members took in the last pass, which the block hasn't
been told of so far (``_tell``), and then the block's own, which move the later members' products (``_move_on``)."""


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


def _tasks(chains: np.ndarray, row: np.ndarray, relatives: np.ndarray) -> np.ndarray:
    """These ``chains`` as the processors take them [tasks, 8 or more], the rest of a task -1: eight of a yes/no trait at once, whose ``row`` is 0 or more, and a measured trait's each with its ``relatives``
    (``draw``), one after the other. Which go together is the same whatever other traits there are, and so are a chain's draws."""
    measured = chains[row[chains] < 0]
    measured = relatives[measured[relatives[measured, 0] == measured]]  # the first of those that are related stands for all
    own = [chains[row[chains] == trait] for trait in np.unique(row[chains]) if trait >= 0]
    tasks = np.full((len(measured) + sum(-(-its.size // LANES) for its in own), max(LANES, relatives.shape[1])), -1, dtype=np.int64)
    tasks[: len(measured), : relatives.shape[1]], first = measured, len(measured)
    for its in own:
        for eight in range(0, its.size, LANES):
            tasks[first, : its[eight : eight + LANES].size], first = its[eight : eight + LANES], first + 1
    return tasks


def shared_by_chains(terms, squares, laws, owner, sizes, products, record, signs, effect, relatives) -> Iterator[tuple[np.ndarray, Likelihoods]]:
    """All chains in lots, the ``_tasks`` of each lot with the ``Likelihoods`` they need, before any of them moves. ``terms`` {trait: [``OWN_TERMS``, members]} are those of the yes/no traits, by the place of a trait's law in
    ``laws``. A member has the more points the further a chain stands from where its likelihood has the peak. So a lot has as many of the traits as there is memory for, at least one, whose points are its own: which
    ones move together changes no draw. A lot's arrays have to be let go before the next is asked for."""
    if not terms:
        yield _tasks(np.arange(owner.size), np.full(owner.size, -1), relatives), all_measured(laws.counts.shape[0], record.shape[0])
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
    of_row, longest, tasks = counts.sum(axis=1), counts.max(axis=1), -(-np.bincount(row[row >= 0], minlength=traits.size) // LANES)
    own = own._replace(line=line.astype(np.float32), middle=2 * np.cumsum(middles) - middles)
    # A processor holds, for one member at a time, what ``_weigh_own`` fills for eight chains.
    standing, single, first = sum(part.nbytes for part in own) + gains.nbytes + line.nbytes + apart.nbytes, np.dtype(np.float32).itemsize, 0
    while first < traits.size:
        together, on_processor = np.cumsum(of_row[first:]), LANES * np.maximum.accumulate(longest[first:])
        needed = standing + single * ((1 + numbers) * together + np.minimum(np.cumsum(tasks[first:]), all_workers()) * on_processor)
        count = traits.size - first if broker is None else max(int(np.searchsorted(needed, broker.reclaimable(HOST), side="right")), 1)
        lot, total = np.arange(first, first + count), int(together[count - 1])
        starts = np.zeros((traits.size, members + 1), dtype=np.int64)
        starts[lot, 1:] = np.cumsum(counts[lot]).reshape(count, members)
        starts[lot, 0] = together[:count] - of_row[lot]
        reason = f"the points at which a piece's effects on yes/no traits are weighed, up to {int(longest[lot].max())} a record"
        with nullcontext() if broker is None else broker.reserve(HOST, int(needed[count - 1]), reason):
            filled = own._replace(starts=starts, mass=np.empty(total, dtype=np.float32), slopes=np.zeros((numbers, total), dtype=np.float32))
            launch(_own_masses, laws, traits, filled, lot, halves, line, apart, filled.mass, filled.slopes)
            yield _tasks(np.flatnonzero((row >= first) & (row < first + count) | (row < 0) & (first == 0)), row, relatives), filled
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


@compiled(nogil=True, fastmath={"reassoc", "contract"})
def _along(load, way):
    """What the covariates explain of a member's correlation with all steps so far. ``way`` has the lanes of the trait's own covariates, and ``load`` as many as any trait's: how
    many are added up decides the order."""
    found = np.float32(0.0)
    for c in range(way.shape[0]):
        found += load[c] * way[c]
    return np.float64(found)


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
def _weight(height):
    """e^height for a height of at most 0, and nothing where that is ``_FAINT`` or less."""
    return where(height, every(_FAINT), exponential(height), every(np.float32(0.0)))


LOTS = ("lane", "node", "normal", "first", "second", "wait")
"""A pass's random numbers for each member: two uniform ones that pick its node and a normal one for its effect, then two that pick a pair and minus the logarithm of one that says whether it trades."""


@compiled(nogil=True)
def _draw_lots(state, side, lots):
    """New ``lots`` [``LOTS``, whole lanes of members], the normal ones times the ``side``, 1 or -1. The rows are those of ``LOTS``: 0 lane, 1 node, 2 normal, 3 first, 4 second, 5 wait."""
    room = lots.shape[1]
    for at in range(0, room, LANES):
        write(lots, at, uniform(state))
        write(lots, room + at, uniform(state))
        write(lots, 2 * room + at, side * normal(uniform(state), uniform(state)))
        write(lots, 3 * room + at, uniform(state))
        write(lots, 4 * room + at, uniform(state))
        write(lots, 5 * room + at, 0.0 - logarithm(0.0 - uniform(state)))


@compiled(nogil=True, error_model="numpy")
def _lay_out(middle, classes, log_density, grid, acts, acting, resting, terms, least):
    """``terms`` [members, ``_TERMS``, nodes] and the ``least`` loss of each member. A node has the log variance ``middle`` [members] + ``grid`` [classes, nodes] in units of 1 / omega. The nodes are filled up to whole
    lanes with some that have no weight."""
    nodes = grid.shape[1]
    zero, none, faint = every(np.float32(0.0)), every(np.float32(-np.inf)), every(_FAINT)
    for j in range(middle.shape[0]):
        of, to = np.int64(classes[j]) * nodes, j * KINDS * nodes
        here, act, rest, top = every(middle[j]), every(acting[j]), every(resting[j]), none
        for at in range(0, nodes, LANES):
            # With y the log of the variance times omega, the share is e^y / (1 + e^y). All comes from e^-|y|, never above 1.
            y = read(grid, of + at) + here
            small = _weight(0.0 - size_of(y))
            whole = 1.0 / (1.0 + small)
            less = small * whole
            level = read(log_density, of + at) + where(read(acts, at), zero, act, rest) - 0.5 * (larger(y, zero) + logarithm(small))
            top = larger(level, top)
            write(terms, to + at, level)
            write(terms, to + nodes + at, where(y, zero, less, whole))
            write(terms, to + 2 * nodes + at, where(y, zero, whole, less))
        highest, lost, most = every(largest(top)), every(np.float32(-1.0)), zero
        for at in range(0, nodes, LANES):
            level = read(terms, to + at) - highest
            write(terms, to + at, where(level, faint, level, none))
            lost = where(level, faint, larger(lost, 0.0 - read(terms, to + nodes + at)), lost)
            most = where(level, faint, larger(most, read(terms, to + 2 * nodes + at)), most)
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
        found = found + read(a, at + c) * read(b, to + c)
    return total(found)


@compiled(nogil=True)
def _close(table, load, lanes, first, close):
    """``close`` [members of a block, ``BLOCK``]: the correlations beside the covariates of the members from ``first`` on with each other."""
    for r in range(close.shape[0]):
        close[r] = np.float32(0.0)
        for q in range(close.shape[0]):
            close[r, q] = np.float32(table[first + r, first + q]) * np.float32(_UNIT) - _inner(load, (first + r) * load.shape[1], load, (first + q) * load.shape[1], lanes)


@compiled(nogil=True)
def _border(members, block):
    """Where a ``block`` begins. The first one has what is left over: so from any other one's border to the last member all are whole registers, half a ``STRETCH`` or more of them."""
    return max(members - (-(-members // BLOCK) - block) * BLOCK, 0)


@compiled(nogil=True)
def _end_of_block(members, member):
    """The border behind the block that a ``member`` is in."""
    return members - (members - 1 - member) // BLOCK * BLOCK


@compiled(nogil=True, fastmath={"contract"})
def _behind(table, member, border, steps):
    """What the ``steps`` [members] of those from a ``border`` on move the correlation of a ``member`` with the residual by, in units of the table's. The registers of a ``STRETCH`` are written out, places 0, 1, 2, 3, 4, 5,
    6 and 7."""
    row, whole = member * steps.shape[0], border + (steps.shape[0] - border) // STRETCH * STRETCH
    a = b = c = d = e = f = g = h = every(np.float32(0.0))
    for start in range(border, whole, STRETCH):
        at = row + start
        a, b = a + read(steps, start) * read_whole(table, at), b + read(steps, start + LANES) * read_whole(table, at + LANES)
        c, d = c + read(steps, start + 2 * LANES) * read_whole(table, at + 2 * LANES), d + read(steps, start + 3 * LANES) * read_whole(table, at + 3 * LANES)
        e, f = e + read(steps, start + 4 * LANES) * read_whole(table, at + 4 * LANES), f + read(steps, start + 5 * LANES) * read_whole(table, at + 5 * LANES)
        g, h = g + read(steps, start + 6 * LANES) * read_whole(table, at + 6 * LANES), h + read(steps, start + 7 * LANES) * read_whole(table, at + 7 * LANES)
    if whole < steps.shape[0]:
        at = row + whole
        a, b = a + read(steps, whole) * read_whole(table, at), b + read(steps, whole + LANES) * read_whole(table, at + LANES)
        c, d = c + read(steps, whole + 2 * LANES) * read_whole(table, at + 2 * LANES), d + read(steps, whole + 3 * LANES) * read_whole(table, at + 3 * LANES)
    return total(((a + b) + (c + d)) + ((e + f) + (g + h)))


@compiled(nogil=True, fastmath={"contract"})
def _tell(table, first, border, steps, sums, moved):
    """``moved`` of the block from ``first`` to its ``border`` after the ``steps`` of all behind it, each what ``_behind`` says; in ``sums`` [``BLOCK``, 8] a member's eight parts. A stretch of all its rows comes in at once, as in
    ``_move_on``: places 0, 1, 2, 3, 4, 5, 6 and 7."""
    members = moved.shape[0]
    whole = border + (members - border) // STRETCH * STRETCH
    sums[:] = np.float32(0.0)
    for start in range(border, whole, STRETCH):
        a, b, c, d = read(steps, start), read(steps, start + LANES), read(steps, start + 2 * LANES), read(steps, start + 3 * LANES)
        e, f, g, h = read(steps, start + 4 * LANES), read(steps, start + 5 * LANES), read(steps, start + 6 * LANES), read(steps, start + 7 * LANES)
        for r in range(border - first):
            at = (first + r) * members + start
            ahead(table, at + STRETCH)
            ahead(table, at + STRETCH + STRETCH // 2)
            one = a * read_whole(table, at) + b * read_whole(table, at + LANES)
            two = c * read_whole(table, at + 2 * LANES) + d * read_whole(table, at + 3 * LANES)
            one = (one + e * read_whole(table, at + 4 * LANES)) + f * read_whole(table, at + 5 * LANES)
            two = (two + g * read_whole(table, at + 6 * LANES)) + h * read_whole(table, at + 7 * LANES)
            write(sums, r * LANES, read(sums, r * LANES) + (one + two))
    for r in range(border - first):
        found = read(sums, r * LANES)
        if whole < members:
            at = (first + r) * members + whole
            one = read(steps, whole) * read_whole(table, at) + read(steps, whole + LANES) * read_whole(table, at + LANES)
            two = read(steps, whole + 2 * LANES) * read_whole(table, at + 2 * LANES) + read(steps, whole + 3 * LANES) * read_whole(table, at + 3 * LANES)
            found = found + (one + two)
        moved[first + r] += total(found)


@compiled(nogil=True, fastmath={"contract"})
def _move_on(table, first, sizes, moved):
    """``moved`` after the steps ``sizes`` of the members of the block from ``first`` on: its own members' and the later ones' correlations with them, in units of the table's. The registers of a ``STRETCH`` are written out, as in
    ``_behind``: places 0, 1, 2, 3, 4, 5, 6 and 7."""
    members = moved.shape[0]
    border = members - (members - first) // BLOCK * BLOCK
    whole = border + (members - border) // STRETCH * STRETCH
    for r in range(sizes.shape[0]):
        for i in range(first, border):
            moved[i] += sizes[r] * np.float32(table[first + r, i])
    for start in range(border, whole, STRETCH):
        a, b = read(moved, start), read(moved, start + LANES)
        c, d = read(moved, start + 2 * LANES), read(moved, start + 3 * LANES)
        e, f = read(moved, start + 4 * LANES), read(moved, start + 5 * LANES)
        g, h = read(moved, start + 6 * LANES), read(moved, start + 7 * LANES)
        for r in range(sizes.shape[0]):
            size, at = every(sizes[r]), (first + r) * members + start
            # The next stretch of the row: two lines of the cache.
            ahead(table, at + STRETCH)
            ahead(table, at + STRETCH + STRETCH // 2)
            a, b = a + size * read_whole(table, at), b + size * read_whole(table, at + LANES)
            c, d = c + size * read_whole(table, at + 2 * LANES), d + size * read_whole(table, at + 3 * LANES)
            e, f = e + size * read_whole(table, at + 4 * LANES), f + size * read_whole(table, at + 5 * LANES)
            g, h = g + size * read_whole(table, at + 6 * LANES), h + size * read_whole(table, at + 7 * LANES)
        write(moved, start, a)
        write(moved, start + LANES, b)
        write(moved, start + 2 * LANES, c)
        write(moved, start + 3 * LANES, d)
        write(moved, start + 4 * LANES, e)
        write(moved, start + 5 * LANES, f)
        write(moved, start + 6 * LANES, g)
        write(moved, start + 7 * LANES, h)
    if whole < members:
        a, b = read(moved, whole), read(moved, whole + LANES)
        c, d = read(moved, whole + 2 * LANES), read(moved, whole + 3 * LANES)
        for r in range(sizes.shape[0]):
            size, at = every(sizes[r]), (first + r) * members + whole
            a, b = a + size * read_whole(table, at), b + size * read_whole(table, at + LANES)
            c, d = c + size * read_whole(table, at + 2 * LANES), d + size * read_whole(table, at + 3 * LANES)
        write(moved, whole, a)
        write(moved, whole + LANES, b)
        write(moved, whole + 2 * LANES, c)
        write(moved, whole + 3 * LANES, d)


@compiled(nogil=True)
def _towards(way, load, member, size):
    """``way`` after a step of a ``member``: what the covariates say of it."""
    for c in range(0, way.shape[0], LANES):
        write(way, c, read(way, c) + every(size) * read(load, member * load.shape[1] + c))


@compiled(nogil=True, error_model="numpy", fastmath={"contract"})
def _visit(first, close, terms, start, own, per, lots, counts, effect, node, moved, load, way, weights, upto, here, sizes, tally, seen):
    """Each member of a block in turn is drawn given all others; ``sizes`` are its steps in the units of ``moved``. An effect is told in the units in which its likelihood has the width 1. There it has the pull ``start`` when the
    visits to the piece begin, ``per`` is how much a step of another moves it for each unit of their correlation, and ``own`` is 1, or 0 for a member that doesn't vary. Where the pass ``counts``, the law's mean, its
    square, the variance and the pull go into the ``tally`` [members, ``SUMS``], and the nodes' weights, plain and times the squared pull, into ``seen``."""
    rows, nodes, zero = sizes.shape[0], terms.shape[2], every(np.float32(0.0))
    for r in range(rows):
        here[r] = moved[first + r] - _inner(load, (first + r) * load.shape[1], way, 0, way.shape[0])
    for r in range(rows):
        j, held = first + r, effect[first + r]
        pull = start[j] + own[j] * held - per[j] * here[r]
        square, at = pull * pull, j * KINDS * nodes
        half = every(np.float32(0.5) * square)
        whole = middle = lost = spread = zero
        for v in range(0, nodes, LANES):
            loss = read(terms, at + nodes + v)
            weight = _weight(read(terms, at + v) - half * loss)
            weight_lost = weight * loss
            whole, middle = whole + weight, middle + weight * read(terms, at + 2 * nodes + v)
            lost, spread = lost + weight_lost, spread + weight_lost * loss
            write(weights, v, weight)
            write(upto, v, whole)
        sums = upwards(whole)
        everything = last(sums)
        # First a lane by the sums of the lanes, then a node by the sums within it.
        lane = reached(whole, sums, every(lots[0, j] * everything))
        within, before = lots[1, j] * upto[nodes - LANES + lane], 0
        for v in range(0, nodes - LANES, LANES):
            before += upto[v + lane] <= within
        chosen = before * LANES + lane
        variance = terms[j, 2, chosen]
        new = pull * variance + np.sqrt(variance) * lots[2, j]
        size = per[j] * (new - held)
        effect[j], node[j], sizes[r] = new, chosen, size * np.float32(_UNIT)
        for q in range(0, BLOCK, LANES):
            write(here, q, read(here, q) + every(size) * read(close, r * BLOCK + q))
        if counts:
            often = np.float32(1.0) / everything
            mean, share, of_nodes = pull * (total(middle) * often), total(lost) * often, total(middle) * often
            tally[j, 0] += mean
            tally[j, 1] += mean * mean
            tally[j, 2] += of_nodes + square * max(total(spread) * often - share * share, np.float32(0.0))
            tally[j, 3] += pull
            if seen.shape[0]:
                to, plain, pulled = j * 2 * nodes, every(often), every(often * square)
                for v in range(0, nodes, LANES):
                    weight = read(weights, v)
                    write(seen, to + v, read(seen, to + v) + weight * plain)
                    write(seen, to + nodes + v, read(seen, to + nodes + v) + weight * pulled)


@compiled(nogil=True, error_model="numpy")
def _trade(table, load, linked, mates, partners, classes, prior, narrow, acts, chance, precise, unit, over, start, own, per, lots, effect, node, moved, steps, way):
    """As many proposals as members have a partner, or one fewer, by chance: two linked ones trade their effects and nodes. Two that are the same always do, so where nobody else is linked an even number in
    every pass would leave the effect at the one that found it first. Each takes the same random numbers whatever comes of it, so the draws that follow don't hang on records without an
    effect. The last of the ``lots``, behind those of the members, is the chance. ``prior`` [classes, nodes]: a node's log weight less half its log variance, ``narrow`` 1 over its variance, both but for what is the member's own: its log ``chance`` [2, members] at rest and to act, and
    ``precise``, 1 over its scale. An effect of 1 has ``unit`` in the units of its likelihood (``_visit``).

    Two effects that are both below the least standard error of any linked member, per standard deviation of the genotypes, stay where they are: the visits alone take so little from one record to another. A trade changes
    nothing about that, so it is left out as often as the one that undoes it, and the posterior is the same. An effect times ``over`` is in that unit. Most members have neither such an effect nor a partner with one, which
    their bits say before anybody looks for the partner (``awake``).

    A member's product hasn't been told of the ``steps`` that those behind its block took in this pass (``BLOCK``), so they are added here."""
    members, awake, bit = steps.shape[0], np.zeros(partners.shape[1], dtype=np.uint64), np.uint64(1)
    for j in range(members):
        if abs(effect[j]) * over[j] >= np.float32(1.0):
            awake[j // WORD] |= bit << np.uint64(j % WORD)
    for proposal in range(1 if lots[3, lots.shape[1] - 1] < np.float32(0.5) else 0, linked.shape[0]):
        j = linked[np.int64(lots[3, proposal] * np.float32(linked.shape[0]))]
        any_awake = awake[j // WORD] & bit << np.uint64(j % WORD)
        for word in range(awake.shape[0]):
            any_awake |= awake[word] & partners[j, word]
        if any_awake == np.uint64(0):
            continue
        i = _partner(partners[j], np.int64(lots[4, proposal] * np.float32(mates[j])))
        if max(abs(effect[j]) * over[j], abs(effect[i]) * over[i]) < np.float32(1.0):
            continue
        held_j, held_i = np.float64(effect[j]), np.float64(effect[i])
        raw_j, raw_i = held_j / unit[j], held_i / unit[i]
        between = np.float64(table[j, i]) * _UNIT - np.float64(_inner(load, j * load.shape[1], load, i * load.shape[1], way.shape[0]))
        link = np.float64(per[i]) * np.float64(per[j]) * between
        sign = 1.0 if link > 0.0 else -1.0
        a, b, new_j, new_i = node[j], node[i], sign * raw_i * unit[j], sign * raw_j * unit[i]
        step_j, step_i = new_j - held_j, new_i - held_i
        now_j, now_i = moved[j] + _behind(table, j, _end_of_block(members, j), steps), moved[i] + _behind(table, i, _end_of_block(members, i), steps)
        at_j = np.float64(start[j]) - np.float64(per[j]) * np.float64(now_j - _inner(load, j * load.shape[1], way, 0, way.shape[0]))
        at_i = np.float64(start[i]) - np.float64(per[i]) * np.float64(now_i - _inner(load, i * load.shape[1], way, 0, way.shape[0]))
        change = step_j * at_j + step_i * at_i - 0.5 * (step_j * step_j * own[j] + step_i * step_i * own[i]) - step_i * step_j * link
        of_j, of_i, act_a, act_b = classes[j], classes[i], np.int64(acts[a]), np.int64(acts[b])
        change += prior[of_j, b] + chance[act_b, j] + prior[of_i, a] + chance[act_a, i] - prior[of_j, a] - chance[act_a, j] - prior[of_i, b] - chance[act_b, i]
        change -= 0.5 * (raw_i * raw_i * (precise[j] * narrow[of_j, b] - precise[i] * narrow[of_i, b]) + raw_j * raw_j * (precise[i] * narrow[of_i, a] - precise[j] * narrow[of_j, a]))
        if change > -np.float64(lots[5, proposal]):
            effect[j], effect[i], node[j], node[i] = np.float32(new_j), np.float32(new_i), b, a
            for member, size in ((j, np.float32(per[j] * step_j)), (i, np.float32(per[i] * step_i))):
                _add_row(size * np.float32(_UNIT), table[member], moved)
                _towards(way, load, member, size)
                own_bit = bit << np.uint64(member % WORD)
                awake[member // WORD] = awake[member // WORD] | own_bit if abs(effect[member]) * over[member] >= np.float32(1.0) else awake[member // WORD] & ~own_bit


@compiled(nogil=True)
def _slopes(rates, stretches, terms, least, seen, sums):
    """``sums`` [numbers, members]: the sum over a law's nodes of what the visits have ``seen`` of them, each node's weight and its weight times h^2 / omega, times the slope of the node's own evidence. The
    evidence of variance v is -log(1 + v omega) / 2 + h^2 / omega share / 2, whose slope in log v is share (loss h^2 / omega - 1) / 2."""
    nodes = terms.shape[2]
    for j in range(least.shape[0]):
        at, to, lost = j * KINDS * nodes, j * 2 * nodes, every(least[j])
        for number in range(rates.shape[0]):
            found = every(np.float32(0.0))
            for v in range(0, nodes, LANES):
                often, loss = read(seen, to + v), lost + read(terms, at + nodes + v)
                slope = 0.5 * read(terms, at + 2 * nodes + v) * (loss * read(seen, to + nodes + v) - often)
                found = found + read(rates, number * nodes + v) * often + read(stretches, number * nodes + v) * slope
            sums[number, j] = total(found)


@compiled(nogil=True, error_model="numpy")
def _passes(table, close, load, lanes, linked, mates, partners, laws, t, size, squares, noise, left, record, signs, products, k, before, passes, key, side, effect, sums):
    """The passes of a measured trait's chain over a piece (``draw``)."""
    members, count, numbers = record.shape[0], laws.counts[t], laws.rates.shape[1]
    of_law, nodes, room = laws.grid.shape[1], -(-count // LANES) * LANES, (members // LANES + 1) * LANES
    # The law's nodes in single precision, filled up to whole lanes.
    log_density, grid = np.full((of_law, nodes), -np.inf, dtype=np.float32), np.zeros((of_law, nodes), dtype=np.float32)
    acts, rates, stretches = np.zeros(nodes, dtype=np.float32), np.zeros((numbers, nodes), dtype=np.float32), np.zeros((numbers, nodes), dtype=np.float32)
    prior, narrow = np.empty((of_law, count)), np.empty((of_law, count))
    for m in range(count):
        acts[m] = laws.acts[t, m]
        for of in range(of_law):
            log_density[of, m], grid[of, m] = laws.log_density[t, of, m], laws.grid[t, of, m]
            prior[of, m], narrow[of, m] = laws.log_density[t, of, m] - 0.5 * laws.grid[t, of, m], np.exp(-laws.grid[t, of, m])
        for number in range(numbers):
            rates[number, m], stretches[number, m] = laws.rates[t, number, m], laws.stretches[t, number, m]
    middle, start, own, per = np.empty(members, dtype=np.float32), np.empty(members, dtype=np.float32), np.empty(members, dtype=np.float32), np.empty(members, dtype=np.float32)
    acting, resting, drawn = np.empty(members, dtype=np.float32), np.empty(members, dtype=np.float32), np.empty(members, dtype=np.float32)
    unit, precise, chance, classes = np.empty(members), np.empty(members), np.empty((2, members)), laws.classes[t]
    for j in range(members):
        omega = max(squares[j] / noise, _LEAST)
        unit[j] = np.sqrt(omega)
        chance[0, j], chance[1, j] = np.log1p(-laws.acting[t, j]), np.log(laws.acting[t, j])
        resting[j], acting[j] = chance[0, j], chance[1, j]
        middle[j], precise[j] = laws.log_scale[t, j] + size + np.log(omega), np.exp(-(laws.log_scale[t, j] + size))
        # Of a record that doesn't vary among the trait's people the product is what rounding leaves, and says nothing.
        start[j], own[j] = signs[j] * products[record[j], k] / (noise * unit[j]) if omega > _LEAST else 0.0, squares[j] / noise / omega
        per[j], drawn[j] = signs[j] * np.sqrt(squares[j] / (left[j] * noise)) / unit[j], effect[j] * unit[j]
    finest, over = 0.0, np.empty(members, dtype=np.float32)
    for j in linked:
        finest = max(finest, unit[j])
    for j in range(members):
        over[j] = finest / unit[j]
    terms, least = np.empty((members, KINDS, nodes), dtype=np.float32), np.empty(members, dtype=np.float32)
    _lay_out(middle, classes, log_density, grid, acts, acting, resting, terms, least)
    moved, way, node = np.zeros(members, dtype=np.float32), np.zeros(lanes, dtype=np.float32), np.zeros(members, dtype=np.int64)
    tally, seen = np.zeros((members, len(SUMS)), dtype=np.float32), np.zeros((members if numbers else 0, 2, nodes), dtype=np.float32)
    weights, upto, here, sizes = np.empty(nodes, dtype=np.float32), np.empty(nodes, dtype=np.float32), np.zeros(BLOCK, dtype=np.float32), np.empty(BLOCK, dtype=np.float32)
    steps, told, blocks = np.zeros(members, dtype=np.float32), np.empty((BLOCK, LANES), dtype=np.float32), -(-members // BLOCK)
    lots, state, seeds = np.empty((len(LOTS), room), dtype=np.float32), np.empty(STATE, dtype=np.uint32), np.empty(LANES, dtype=np.int64)
    for lane in range(LANES):
        seeds[lane] = key + (lane << KEY)  # a key has the lower half of the bits
    begin(seeds, state)
    for turn in range(before + passes):
        _draw_lots(state, side, lots)
        for block in range(blocks):
            first, end = _border(members, block), _border(members, block + 1)
            taken = sizes[: end - first]
            _tell(table, first, end, steps, told, moved)
            _visit(first, close[first:end], terms, start, own, per, lots, turn >= before, drawn, node, moved, load, way, weights, upto, here, taken, tally, seen)
            _move_on(table, first, taken, moved)
            for r in range(end - first):
                steps[first + r] = taken[r]
                _towards(way, load, first + r, taken[r] * np.float32(1.0 / _UNIT))
        _trade(table, load, linked, mates, partners, classes, prior, narrow, acts, chance, precise, unit, over, start, own, per, lots, drawn, node, moved, steps, way)
    if numbers:
        _slopes(rates, stretches, terms, least, seen, sums[len(SUMS) :])
    for j in range(members):
        per_unit = 1.0 / unit[j]
        effect[j] = drawn[j] * per_unit
        sums[0, j], sums[1, j] = tally[j, 0] * per_unit, tally[j, 1] * per_unit * per_unit
        sums[2, j], sums[3, j] = tally[j, 2] * per_unit * per_unit, tally[j, 3] * unit[j]


_OF_MEMBER = ("pull", "bend", "share", "scale", "square over bend", "square", "no effect", "an effect of 1", "a product of 1 with the residual", "the likelihood's peak")
"""What a visit takes of a yes/no trait's member, in the units of a chain of its largest size: its curve, its curve's ``_scale``, and in ``no effect`` where the parabola about the reference has its peak."""


def own_numbers(nodes: int, numbers: int) -> int:
    """The numbers in single precision that a processor holds of each member while it draws eight chains of a yes/no trait (``_own_passes``), whose law has so many ``nodes`` and is made of ``numbers``."""
    return len(_OF_MEMBER) + len(_OF_LAW) * nodes + LANES * (len(("product", "effect", "node", "moved")) + len(SUMS) + numbers)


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
    before it, first the narrow nodes and then the points of the ``line``: which of these have any, the sum of all, the effect's mean and the likelihood's slope at no effect. Under a narrow node an effect has ``tight`` times the node's variance about its ``centre``.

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
    return first, last, total, mean / total, steep


@compiled(nogil=True, error_model="numpy")
def _own_draw(line, close, first, last, total, mean, tight, centre, narrow, heights, state, places):
    """The effects' variances times the ``total``, and an effect drawn for each chain, whose narrow node goes into ``places`` [2, 8], -1 for none. ``narrow`` and ``heights`` have the weights alone afterwards.

    A node or point is taken where the sum of the weights first goes beyond a uniform number's part of all. So one whose weight rounding hides in the sum is never taken; and as a number of single precision times one
    below 1 is always less than itself, there is always one."""
    nodes, target = close.shape[1], uniform(state) * total
    spread = before = place = every(np.float32(0.0))
    for node in range(nodes):
        reached, away = read(narrow, LANES * node), read(centre, LANES * node) - mean
        weight, before = reached - before, reached
        spread, place = spread + weight * (away * away + close[1, node] * read(tight, LANES * node)), place + at_most(reached, target)
        write(narrow, LANES * node, weight)
    for p in range(first, last):
        reached, away = read(heights, LANES * p), line[p] - mean
        weight, before = reached - before, reached
        spread, place = spread + weight * (away * away), place + at_most(reached, target)
        write(heights, LANES * p, weight)
    write(places, 0, place)
    write(places, LANES, normal(uniform(state), uniform(state)))
    for lane in range(LANES):
        at = np.int64(places[lane])
        if at < nodes:
            places[LANES + lane] = centre[LANES * at + lane] + np.sqrt(close[1, at] * tight[LANES * at + lane]) * places[LANES + lane]
        else:
            places[lane], places[LANES + lane] = np.float32(-1.0), line[first + at - nodes]
    return spread, read(places, LANES)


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
def _trade_own(products, table, load, linked, partners, of_member, law, close, root, less, effect, node, moved, way, row, state, places):
    """``_trade`` for eight chains of a yes/no trait, which all propose the same two members, but each has its own effects there and decides for itself, also by chance whether it takes part in the ``first`` proposal. The densities are those of the effects under their narrow nodes,
    or under all wide ones together. Two effects stay where they are if both lie under narrow nodes, where a trade moves nothing that a visit doesn't, or if one's node is narrow for one of the two members and not
    for the other. The same goes for the way back."""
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
        shift_j = (own[6] - _own_pull(j, products, root, load, moved, way) * own[8]) / less - far_j - link_j * far_i
        shift_i = (other[6] - _own_pull(i, products, root, load, moved, way) * other[8]) / less - far_i - link_i * far_j
        change = _traded(own, other, less, shift_j, shift_i, link_j, link_i, far_j, far_i, new_j, new_i)
        change = change + _law_at(new_j, b, law[j], close[j], places) + _law_at(new_i, a, law[i], close[i], places)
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


@compiled(nogil=True, error_model="numpy")
def _own_passes(chains, products, record, signs, table, load, lanes, linked, partners, squares, own, row, sizes, rates, stretches, before, passes, root, keys, effect, steps, found):
    """The passes of eight chains of a yes/no trait at once, ``draw``'s for a measured one: those of its row ``row`` in ``own``. Where it has fewer ``chains`` left, the places of -1 go along with the first and are let go.

    An effect lies under one of the narrow nodes, ``node``, or at a point of all wide ones together, -1. Every array has eight lanes beside each other for what it is told of, a member, a node or a point."""
    single = np.float32
    members, count, numbers = record.shape[0], rates.shape[1], rates.shape[0]
    nodes, summed = -(-count // LANES) * LANES, found.shape[1] - numbers
    units, close, starts, middle, longest = own.units[row], own.close[row][:, :, :nodes], own.starts[row], own.middle[row], 0
    of_member, law = _told(own.curve[row], units, own.law[row, :, :, :count])
    for j in range(members):
        longest = max(longest, starts[j + 1] - starts[j])
    own_products, held, node, moved = np.empty(members * LANES, dtype=single), np.empty(members * LANES, dtype=single), np.zeros(members * LANES, dtype=single), np.zeros(members * LANES, dtype=single)
    way, whole_row, state, each, key = np.zeros(lanes * LANES, dtype=single), np.empty(members, dtype=single), np.empty(STATE, dtype=np.uint32), np.empty(LANES, dtype=single), np.empty(LANES, dtype=np.int64)
    for lane in range(LANES):
        k = chains[lane] if chains[lane] >= 0 else chains[0]
        each[lane], key[lane] = np.exp(0.5 * (sizes[k] - own.largest[row])), keys[k]
        for j in range(members):
            own_products[LANES * j + lane], held[LANES * j + lane] = signs[j] * products[record[j], k], effect[k, j]
    begin(key, state)
    tight, centre, narrow, heights = np.empty(nodes * LANES, dtype=single), np.empty(nodes * LANES, dtype=single), np.empty(nodes * LANES, dtype=single), np.empty(longest * LANES, dtype=single)
    places, sums, root_here = np.empty(2 * LANES, dtype=single), np.zeros((members, found.shape[1] * LANES), dtype=single), root.astype(single)
    single_rates, single_stretches, less = rates.astype(single), stretches.astype(single), read(each, 0)
    for turn in range(before + passes):
        for j in range(members):
            here, there, was = of_member[j], slice(starts[j], starts[j + 1]), read(held, LANES * j)
            at, reach = _own_pull(j, own_products, root_here, load, moved, way), (starts[j + 1] - starts[j]) // 2
            shift = (here[6] - at * here[8] - was * here[7]) / less if squares[j] > 0.0 else every(single(0.0))
            line = own.line[middle - reach : middle + reach]
            first, last, total, mean, steep = _weigh_own(line, own.mass[there], own.whole[row, j], close[j], here, less, shift, tight, centre, narrow, heights)
            spread, new = _own_draw(line, close[j], first, last, total, mean, tight, centre, narrow, heights, state, places)
            write(node, LANES * j, read(places, 0))
            if turn >= before:
                own_sums = sums[j]
                for of, value in enumerate((mean, mean * mean, spread / total, at + single(squares[j]) * was)):
                    write(own_sums, LANES * of, read(own_sums, LANES * of) + value)
                for number in range(numbers):
                    slope, at_sum = _own_slope(single_rates[number], single_stretches[number], own.slopes[number, there], first, last, tight, centre, steep, narrow, heights), (summed + number) * LANES
                    write(own_sums, at_sum, read(own_sums, at_sum) + slope / total)
            new = new * less / here[7]
            write(held, LANES * j, new)
            _own_step(j, new - was, root_here, table, load, moved, way, whole_row)
        _trade_own(own_products, table, load, linked, partners, of_member, law, close, root_here, less, held, node, moved, way, whole_row, state, places)
    for lane in range(LANES):
        k = chains[lane]
        if k >= 0:
            for j in range(members):
                unit = np.float64(each[lane]) / units[0, j]
                effect[k, j] = held[LANES * j + lane]
                steps[k, j] = np.float64(effect[k, j]) - steps[k, j]
                for of in range(found.shape[1]):
                    found[k, of, j] = sums[j, LANES * of + lane]
                found[k, 0, j] *= unit
                found[k, 1, j] *= unit * unit
                found[k, 2, j] *= unit * unit


@compiled(nogil=True, error_model="numpy")
def _hand_on(table, load, lanes, squares, left, record, signs, steps, passed, chains, products):
    """What a chain's ``steps`` [members] at a piece take off the ``products`` of the related ``chains``, itself among them, whose residuals they move ``passed`` times as far as its own: the table's rows times the steps,
    less what the covariates explain. The products are by record, so each has its change once, however many members are copies of it."""
    moved, way, change = np.zeros(record.shape[0], dtype=np.float32), np.zeros(lanes, dtype=np.float32), np.zeros(products.shape[0])
    for i in range(record.shape[0]):
        size = np.float32(signs[i] * np.sqrt(squares[i] / left[i]) * steps[i])
        if size != np.float32(0.0):
            _add_row(size * np.float32(_UNIT), table[i], moved)
            _towards(way, load, i, size)
    for j in range(record.shape[0]):
        change[record[j]] = np.sqrt(squares[j] / left[j]) * np.float64(moved[j] - _inner(load, j * load.shape[1], way, 0, way.shape[0]))
    for place in range(chains.shape[0]):
        if passed[place] != 0.0:
            for r in range(change.shape[0]):
                products[r, chains[place]] -= passed[place] * change[r]


@compiled(nogil=True, error_model="numpy")
def _density(laws, t, j, size, value):
    """The log density of member j's effect at this ``value`` under the law of trait t, its log variances up by ``size`` and its node summed over, but for what all laws have in common."""
    of, middle, acting, resting = laws.classes[t, j], laws.log_scale[t, j] + size, np.log(laws.acting[t, j]), np.log1p(-laws.acting[t, j])
    top, found = -np.inf, 0.0
    for m in range(laws.counts[t]):
        variance = laws.grid[t, of, m] + middle
        height = _worth(laws.log_density[t, of], laws.acts[t], acting, resting, m) - 0.5 * variance
        if value != 0.0:
            height -= 0.5 * value * value * np.exp(-variance)
        if height > top:
            top, found = height, found * np.exp(top - height) + 1.0
        elif height > -np.inf:
            found += np.exp(height - top)
    return top + np.log(found)


@compiled(nogil=True, error_model="numpy")
def _exchange(table, load, lanes, laws, owner, sizes, squares, noise, left, record, signs, chains, partner, passed, key, products, effect, steps):
    """At every record two of the related ``chains`` may have each other's effect, a chain and the one in the place of its ``partner``, or -1. To leave one source and be found again by the other, a clear effect would have to be
    missing in between, which hardly ever happens. An exchange undoes itself, so it is taken by the ratio of the posterior's densities. The ``products`` know all steps, and learn of these.

    Two effects that are both below the least standard error stay where they are, as in ``_trade``. The random numbers are lanes of the chain's ``key`` that no pass uses, one for each record whatever comes of it."""
    members = record.shape[0]
    room, seeds, state, step = -(-members // LANES) * LANES, np.empty(LANES, dtype=np.int64), np.empty(STATE, dtype=np.uint32), np.zeros(members)
    lots, both = np.empty(room, dtype=np.float32), np.empty(chains.shape[0])
    for lane in range(LANES):
        seeds[lane] = key + (LANES + lane << KEY)
    begin(seeds, state)
    for a in chains:
        if partner[a] < 0:
            continue
        b = chains[partner[a]]
        for at in range(0, room, LANES):
            write(lots, at, uniform(state))
        for place in range(chains.shape[0]):
            both[place] = passed[a, place] - passed[b, place]
        finest, shared = max(1.0 / noise[a], 1.0 / noise[b]), passed[a, partner[a]] / noise[b]
        for j in range(members):
            of_a, of_b = np.float64(effect[a, j]), np.float64(effect[b, j])
            if max(of_a * of_a, of_b * of_b) * squares[j] * finest < 1.0:
                continue
            size = of_b - of_a
            change = size * signs[j] * (products[record[j], a] / noise[a] - products[record[j], b] / noise[b]) - 0.5 * size * size * squares[j] * (1.0 / noise[a] + 1.0 / noise[b] - 2.0 * shared)
            change += _density(laws, owner[a], j, sizes[a], of_b) - _density(laws, owner[a], j, sizes[a], of_a)
            change += _density(laws, owner[b], j, sizes[b], of_a) - _density(laws, owner[b], j, sizes[b], of_b)
            if np.log(np.float64(lots[j])) < change:
                effect[a, j], effect[b, j], step[j] = np.float32(of_b), np.float32(of_a), size
                steps[a, j] += size
                steps[b, j] -= size
                _hand_on(table, load, lanes, squares, left, record, signs, step, both, chains, products)
                step[j] = 0.0


@compiled(nogil=True)
def _mixed(chains, passed, steps):
    """The ``steps`` [chains, members] of related ``chains`` become what the residual of each takes: every one's, as often as it is ``passed`` on to it [chains, places]."""
    own = np.zeros((chains.shape[0], steps.shape[1]))
    for source in chains:
        for place in range(chains.shape[0]):
            if passed[source, place] != 0.0:
                for j in range(steps.shape[1]):
                    own[place, j] += passed[source, place] * steps[source, j]
    for place in range(chains.shape[0]):
        steps[chains[place]] = own[place]


@compiled(parallel=True, nogil=True, error_model="numpy")
def draw(
    tasks, products, record, signs, tables, among, loads, lanes, left, linked, ends, partners, laws, own, owner, covered, sizes, squares, noise, before, passes, keys, sides, passed, partner, effect, steps, found,
):
    """``before`` and ``passes`` Gibbs passes of the chains of each of the ``tasks`` [tasks, 8 or more] (``_tasks``) over a piece, trades after each, under the law of the chain's ``owner`` with its ``sizes`` added to
    all log variances: ``effect`` [chains, members] in place, the ``steps`` from what stands there, and in ``found`` [chains, ``SUMS`` and then the law's numbers, members]
    the sums of the ``passes``. The measured chains of one task are related: a step of one moves the residual of the task's chain in each place ``passed`` [chains, places] times as far as its own. So they are drawn one
    after the other, each with ``products`` that know the steps before it, then ``_exchange`` effects with their ``partner`` [chains], and their ``steps`` are what their residuals take. ``loads`` with their ``lanes``, what is ``left`` (``_loads``) and who may trade (``links``) are by set of people's weights and covariates, and ``covered`` [traits] says
    which is a trait's. ``among`` [sets]: which of the ``tables`` [sets of weights, members, members] is that of its weights. ``own``: the likelihoods of the yes/no traits' records.
    Each chain takes the random numbers of its key, a measured trait's the normal ones times its side, 1 or -1 (``keys``, ``sides``)."""
    blocks = -(-record.shape[0] // BLOCK)
    close, choices = np.empty((lanes.shape[0], record.shape[0], BLOCK), dtype=np.float32), np.empty((lanes.shape[0], record.shape[0]), dtype=np.int64)
    for one in numba.prange(lanes.shape[0] * blocks):
        s, block = np.int64(one) // blocks, np.int64(one) % blocks
        first, end = _border(record.shape[0], block), _border(record.shape[0], block + 1)
        _close(tables[among[s]], loads[s], lanes[s], first, close[s, first:end])
        for j in range(first, end):
            choices[s, j] = _partner_count(partners[s, j])
    for one in numba.prange(tasks.shape[0]):
        k = tasks[one, 0]
        t = owner[k]
        table, count = tables[among[covered[t]]], laws.counts[t]
        load = loads[covered[t]]
        together = 1
        while together < tasks.shape[1] and tasks[one, together] >= 0:
            together += 1
        able, mates = linked[ends[covered[t]] : ends[covered[t] + 1]], partners[covered[t]]
        if own.which[t] >= 0:
            _own_passes(
                tasks[one, :LANES], products, record, signs, table, load, lanes[covered[t]], able, mates, squares[k], own, own.which[t], sizes, laws.rates[t, :, :count], laws.stretches[t, :, :count], before, passes, signs * np.sqrt(squares[k] / left[covered[t]]),
                keys, effect, steps, found,
            )
        else:
            for place in range(together):
                k = tasks[one, place]
                mine = effect[k]
                _passes(
                    table, close[covered[t]], load, lanes[covered[t]], able, choices[covered[t]], mates, laws, owner[k], sizes[k], squares[k], noise[k], left[covered[t]], record, signs, products, k, before, passes, keys[k],
                    sides[k], mine, found[k],
                )
                for j in range(mine.size):
                    steps[k, j] = np.float64(mine[j]) - steps[k, j]
                if together > 1:
                    _hand_on(table, load, lanes[covered[t]], squares[k], left[covered[t]], record, signs, steps[k], passed[k], tasks[one, :together], products)
            if together > 1:
                k = tasks[one, 0]
                _exchange(
                    table, load, lanes[covered[t]], laws, owner, sizes, squares[k], noise, left[covered[t]], record, signs, tasks[one, :together], partner, passed, keys[k], products, effect, steps,
                )
                _mixed(tasks[one, :together], passed, steps)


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
