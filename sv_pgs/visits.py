"""A piece's records drawn anew in every chain: the compiled loops of ``piece_chains``.

A member's effect is drawn from its law given all others, its node summed over. The step comes off the others' products by the piece's table of correlations, less what the
covariates explain of them. A record's effect on a yes/no trait has the likelihood that it has by itself (``yes_no_terms``), at a noise of 1: it is proposed from parabolas in its place, and taken
by the ratio of the two (``bent``).

After every pass linked members may trade places: the effects of two records, with their nodes, or their negatives where the correlation is negative. Without that a chain
leaves an effect at the record that found it first. Which pair is proposed depends on the correlations beside the covariates alone, and a trade undoes itself, so it
is taken by the ratio of the posterior's densities."""
from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numba
import numpy as np

from sv_pgs.compiled import compiled
from sv_pgs.lanes import LANES, STATE, ahead, begin, every, larger, largest, last, reached, read, read_whole, size_of, smaller, square_root, total, uniform, upwards, where, write
from sv_pgs.exponentials import WIDEST, exponential, growth, logarithm, normal
from sv_pgs.host_kernels import launch
from sv_pgs.piece_sweeps import _UNIT, _add_row
from sv_pgs.yes_no_terms import Terms, _leaning, _lost_over, _peak, _scale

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

BENT = ("pull", "bend", "share", "scale", "peak", "curvature")
"""What the visits to a yes/no trait's member need, in standard errors: its likelihood's ``OWN_TERMS``, what ``_lost_over`` is times there, and the likelihood's ``peak`` with its ``curvature``."""

WAYS = ("level", "place", "height", "slope", "curvature", "mean", "part")
"""What a visit to a yes/no trait's member works out for each node: the parabola that touches the log likelihood in the ``place``, with its ``height``, ``slope`` and ``curvature`` there, the normal law that the node has with it,
the ``mean`` and which ``part`` of the node's own variance, and the log of the node's weight but for the root of the part."""

_AWAY = np.float32(10.0**2)
"""An effect further than ten deviations from where its node would propose one is left from a law that was wider: neither the law nor the likelihood lets one get there. Any proposal takes its place."""


@compiled(parallel=True, nogil=True, error_model="numpy")
def _bend(squares, terms, found):
    """``found`` [rows, members, ``BENT``] for the ``terms`` [rows, ``OWN_TERMS``, members] and ``squares`` [rows, members]. A record that doesn't vary among a trait's people has a likelihood that says nothing."""
    for row in numba.prange(squares.shape[0]):
        for j in range(squares.shape[1]):
            pull, bend, share = terms[row, 0, j], terms[row, 1, j], terms[row, 2, j]
            if not squares[row, j] > 0.0:
                pull, bend, share = 0.0, 1.0, 0.5
            peak = _peak(pull, bend, share, 1.0)
            found[row, j, 0], found[row, j, 1], found[row, j, 2] = pull, bend, share
            found[row, j, 3], found[row, j, 4], found[row, j, 5] = _scale(bend, share, 1.0), peak, _leaning(peak, bend, share, 1.0)[1]


def bent(terms: dict[int, np.ndarray], owner: np.ndarray, squares: np.ndarray, laws: int) -> tuple[np.ndarray, np.ndarray]:
    """What the visits to the yes/no traits' records need and all chains of a trait share. ``terms`` {trait: [``OWN_TERMS``, members]} are by the place of the trait's law among so many ``laws``, the others are measured.
    Each law's row, -1 for a measured trait's, and [rows, members, ``BENT``].

    Given all others, whose effects move the log odds along a record's own genotype by B since the reference, an effect b has the log likelihood s b - K(b + B) (``yes_no_terms``). A visit proposes an effect from the law with
    parabolas in the likelihood's place, all nodes in closed form as for a measured trait, and takes it or stays by the ratio of the two (Hastings 1970): the posterior is the exact one, whatever the parabolas are. They
    only say how often a chain moves, and follow from the others' effects alone.

    Each node has a parabola of its own, which touches the likelihood near where the node's effects then lie (``_touching``). So it is right for the narrow nodes at no effect and for the wide ones where the likelihood and the
    node's own law meet, also where hardly a case or a control is expected and the likelihood is no parabola at all: it rises steeply and then gets flat."""
    traits, rows = np.array(sorted(terms), dtype=np.int64), np.full(laws, -1, dtype=np.int64)
    rows[traits] = np.arange(traits.size)
    found = np.empty((traits.size, squares.shape[1], len(BENT)), dtype=np.float32)
    if traits.size:
        launch(_bend, np.stack([squares[np.argmax(owner == trait)] for trait in traits]), np.stack([terms[trait] for trait in traits.tolist()]), found)
    return rows, found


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


LOTS = ("lane", "node", "normal", "first", "second", "wait", "stay")
"""A pass's random numbers for each member: two uniform ones that pick its node and a normal one for its effect, then two that pick a pair and minus the logarithm of one that says whether it trades. A yes/no trait has one more
such logarithm, which says whether the effect is taken."""


@compiled(nogil=True)
def _draw_lots(state, side, lots):
    """New ``lots`` [``LOTS``, whole lanes of members], the normal ones times the ``side``, 1 or -1. The rows are those of ``LOTS``: 0 lane, 1 node, 2 normal, 3 first, 4 second, 5 wait and, for a yes/no trait alone, 6 stay."""
    room = lots.shape[1]
    for at in range(0, room, LANES):
        write(lots, at, uniform(state))
        write(lots, room + at, uniform(state))
        write(lots, 2 * room + at, side * normal(uniform(state), uniform(state)))
        write(lots, 3 * room + at, uniform(state))
        write(lots, 4 * room + at, uniform(state))
        for of in range(5, lots.shape[0]):
            write(lots, of * room + at, 0.0 - logarithm(0.0 - uniform(state)))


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


@compiled(nogil=True, error_model="numpy")
def _lay_own(middle, classes, log_density, grid, acts, acting, resting, terms):
    """``terms`` of a yes/no trait's members, as in ``_lay_out``, but a node's log weight alone and its variance: how much of it is left once the member is seen hangs on where the likelihood is touched."""
    nodes, zero = grid.shape[1], every(np.float32(0.0))
    for j in range(middle.shape[0]):
        of, to = np.int64(classes[j]) * nodes, j * KINDS * nodes
        here, act, rest = every(middle[j]), every(acting[j]), every(resting[j])
        for at in range(0, nodes, LANES):
            y = read(grid, of + at) + here
            small = exponential(0.0 - size_of(y))
            write(terms, to + at, read(log_density, of + at) + where(read(acts, at), zero, act, rest))
            write(terms, to + nodes + at, where(y, zero, 1.0 / small, small))
            write(terms, to + 2 * nodes + at, zero)


@compiled(nogil=True)
def _chosen(whole, upto, first, second):
    """The node that two uniform numbers pick by the weights' sums within each lane, ``upto`` every node and the ``whole`` ones: first a lane by the sums of the lanes, then a node by the sums within it."""
    nodes, sums = upto.shape[0], upwards(whole)
    lane = reached(whole, sums, every(first * last(sums)))
    within, before = second * upto[nodes - LANES + lane], 0
    for v in range(0, nodes - LANES, LANES):
        before += upto[v + lane] <= within
    return before * LANES + lane


@compiled(nogil=True, error_model="numpy")
def _nodes_of(middle, classes, log_density, grid, acts, acting, resting, effect, lots, upto, node):
    """The ``node`` of each ``effect`` in units of 1 / omega^1/2, drawn from the law given the effect: between two reads a chain keeps no nodes, and its next visits ask for them (``_beside``)."""
    nodes, zero = grid.shape[1], every(np.float32(0.0))
    for j in range(middle.shape[0]):
        of, here, act, rest = np.int64(classes[j]) * nodes, every(middle[j]), every(acting[j]), every(resting[j])
        half, top = np.float32(0.5) * effect[j] * effect[j], every(np.float32(-np.inf))
        for at in range(0, nodes, LANES):
            y = read(grid, of + at) + here
            height = read(log_density, of + at) + where(read(acts, at), zero, act, rest) - 0.5 * y - half * (1.0 + growth(smaller(zero - y, every(WIDEST))))
            top = larger(top, height)
            write(upto, at, height)
        highest, whole = every(largest(top)), zero
        for at in range(0, nodes, LANES):
            whole = whole + _weight(read(upto, at) - highest)
            write(upto, at, whole)
        node[j] = _chosen(whole, upto, lots[0, j], lots[1, j])


@compiled(nogil=True, error_model="numpy")
def _lost_at(own, far):
    """K at ``far`` standard errors from the reference, for one place or eight."""
    return own[3] * _lost_over(own[1] * far, own[2])


@compiled(nogil=True, error_model="numpy", fastmath={"contract"})
def _touching(own, shift, terms, at, ways):
    """``ways`` [``WAYS``, nodes] of a member of a yes/no trait, the others having moved the log odds along it by ``shift``, and the highest level; its ``terms`` begin ``at``. The rows are 0 level, 1 place, 2 height, 3 slope,
    4 curvature, 5 mean and 6 part.

    A node with the variance v would have its effects about the place where the log likelihood less b^2 / 2 v is highest. The search begins where that is for the parabola about the likelihood's peak and takes one step of Newton's; the
    parabola touches the likelihood where that leads, and its normal law's mean is one step further. Its curvature is no more than the likelihood's mean one over the next two deviations on either side: so an effect further
    out, where the likelihood gets flat, isn't one that a chain can hardly leave."""
    nodes, one, half, zero, two = ways.shape[1], np.float32(1.0), np.float32(0.5), every(np.float32(0.0)), np.float32(2.0)
    pull, bend, share, per_bend, widest = every(own[0]), every(own[1]), every(own[2]), every(one / own[1]), every(WIDEST)
    here, away, sharp, scale, top = every(shift), every(own[4] - shift), every(own[5]), every(own[3]), every(np.float32(-np.inf))
    for v in range(0, nodes, LANES):
        variance = read(terms, at + nodes + v)
        held = variance * sharp
        place = away * (held / (one + held))
        grown = growth(smaller(bend * (here + place), widest))
        per = one / (one + share * grown)
        curved = (one + grown) * per * per
        place = variance / (one + variance * curved) * (pull - per_bend * (grown * per) + curved * place)
        along = bend * (here + place)
        within = smaller(along, widest)
        grown = growth(within)
        per = one / (one + share * grown)
        leaning, curved = grown * per, (one + grown) * per * per
        slope = pull - per_bend * leaning
        height = pull * place - scale * (logarithm(share * grown) + (along - within) - share * along)
        # Of a node without a variance no distance matters: any above 0.
        out = two * square_root(variance / (one + variance * curved)) + every(_LEAST)
        per_out = per_bend / out
        beyond, before = growth(smaller(along + bend * out, widest)), growth(smaller(along - bend * out, widest))
        curved = smaller(curved, smaller((beyond / (one + share * beyond) - leaning) * per_out, (leaning - before / (one + share * before)) * per_out))
        curved = larger(curved, zero)
        part = one / (one + variance * curved)
        lean = slope + curved * place
        mean = lean * (variance * part)
        level = read(terms, at + v) + height - place * (slope + half * curved * place) + half * lean * mean
        top = larger(level, top)
        write(ways, v, level)
        write(ways, nodes + v, place)
        write(ways, 2 * nodes + v, height)
        write(ways, 3 * nodes + v, slope)
        write(ways, 4 * nodes + v, curved)
        write(ways, 5 * nodes + v, mean)
        write(ways, 6 * nodes + v, part)
    return largest(top)


@compiled(nogil=True, error_model="numpy")
def _beside(own, ways, node, shift, effect):
    """By how much the log likelihood of an ``effect`` is above the parabola of its ``node``."""
    out = effect - ways[1, node]
    return own[0] * effect - _lost_at(own, shift + effect) - (ways[2, node] + out * (ways[3, node] - np.float32(0.5) * ways[4, node] * out))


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
def _visit(first, close, terms, own_curves, ways, start, own, per, lots, counts, effect, node, moved, load, way, weights, upto, here, sizes, tally, seen):
    """Each member of a block in turn is drawn given all others; ``sizes`` are its steps in the units of ``moved``. An effect is told in the units in which its likelihood has the width 1. There it has the pull ``start`` when the
    visits to the piece begin, ``per`` is how much a step of another moves it for each unit of their correlation, and ``own`` is 1, or 0 for a member that doesn't vary. Where the pass ``counts``, the law's mean, its
    square, the variance and the pull go into the ``tally`` [members, ``SUMS``], and the nodes' weights, plain and times the squared pull, into ``seen``; for a yes/no trait plain and times b^2 / v - 1 for the effects b under a
    node of variance v.

    A yes/no trait's effect is a proposal from the law and the nodes' parabolas (``bent``), taken by what the likelihood is more above its own than at the effect that was there (``ways``, of whose rows 3 is the slope, 4 the curvature, 5 the mean and
    6 the part). What
    is averaged is the proposals' law, and where one may be turned down that chance times the difference between the old effect and the proposed one: so the mean is that of the effects after the visits, without the scatter
    of a draw."""
    rows, nodes, zero, one, half = sizes.shape[0], terms.shape[2], every(np.float32(0.0)), np.float32(1.0), np.float32(0.5)
    for r in range(rows):
        here[r] = moved[first + r] - _inner(load, (first + r) * load.shape[1], way, 0, way.shape[0])
    for r in range(rows):
        j, held = first + r, effect[first + r]
        pull = start[j] + own[j] * held - per[j] * here[r]
        at, whole, middle, lost, spread = j * KINDS * nodes, zero, zero, zero, zero
        if own_curves is None:
            square = pull * pull
            halved = every(half * square)
            for v in range(0, nodes, LANES):
                loss = read(terms, at + nodes + v)
                weight = _weight(read(terms, at + v) - halved * loss)
                weight_lost = weight * loss
                whole, middle = whole + weight, middle + weight * read(terms, at + 2 * nodes + v)
                lost, spread = lost + weight_lost, spread + weight_lost * loss
                write(weights, v, weight)
                write(upto, v, whole)
            chosen = _chosen(whole, upto, lots[0, j], lots[1, j])
            variance = terms[j, 2, chosen]
            new = pull * variance + np.sqrt(variance) * lots[2, j]
        else:
            curve = own_curves[j]
            shift = curve[0] - pull
            highest = every(_touching(curve, shift, terms, at, ways))
            for v in range(0, nodes, LANES):
                place, part = read(ways, 5 * nodes + v), read(ways, 6 * nodes + v)
                weight = _weight(read(ways, v) - highest) * square_root(part)
                whole, middle = whole + weight, middle + weight * place
                spread = spread + weight * (part * read(terms, at + nodes + v) + place * place)
                write(weights, v, weight)
                write(upto, v, whole)
            chosen = _chosen(whole, upto, lots[0, j], lots[1, j])
            old = node[j]
            new = ways[5, chosen] + np.sqrt(ways[6, chosen] * terms[j, 1, chosen]) * lots[2, j]
            gained, out = _beside(curve, ways, chosen, shift, new) - _beside(curve, ways, old, shift, held), held - ways[5, old]
            if out * out > _AWAY * (ways[6, old] * terms[j, 1, old]):
                gained = np.float32(np.inf)
            proposed, picked = new, chosen
            if not gained > -lots[6, j]:
                new, chosen = held, old
        size = per[j] * (new - held)
        effect[j], node[j], sizes[r] = new, chosen, size * np.float32(_UNIT)
        for q in range(0, BLOCK, LANES):
            write(here, q, read(here, q) + every(size) * read(close, r * BLOCK + q))
        if counts:
            often = one / total(whole)
            if own_curves is None:
                share, of_nodes = total(lost) * often, total(middle) * often
                mean = pull * of_nodes
                squared, variance = mean * mean, of_nodes + square * max(total(spread) * often - share * share, np.float32(0.0))
            else:
                stays = np.float32(0.0) - growth(min(gained, np.float32(0.0)))
                centre = total(middle) * often
                mean, variance = centre + stays * (held - proposed), max(total(spread) * often - centre * centre, np.float32(0.0))
                squared = centre * centre + stays * (held * held - proposed * proposed)
            tally[j, 0] += mean
            tally[j, 1] += squared
            tally[j, 2] += variance
            tally[j, 3] += pull
            if seen.shape[0]:
                to, plain = j * 2 * nodes, every(often)
                for v in range(0, nodes, LANES):
                    weight = read(weights, v) * plain
                    if own_curves is None:
                        pulled = every(square)
                    else:
                        part = read(ways, 6 * nodes + v)
                        pulled = part + (read(ways, 3 * nodes + v) + read(ways, 4 * nodes + v) * read(ways, nodes + v)) * read(ways, 5 * nodes + v) * part - one
                    write(seen, to + v, read(seen, to + v) + weight)
                    write(seen, to + nodes + v, read(seen, to + nodes + v) + weight * pulled)
                if own_curves is not None and stays > 0.0:
                    for m, far, times in ((old, held, stays), (picked, proposed, -stays)):
                        seen[j, 0, m] += times
                        if terms[j, 1, m] > 0.0:
                            seen[j, 1, m] += times * (far * far / terms[j, 1, m] - one)


@compiled(nogil=True, error_model="numpy")
def _bent_gain(curves, shifts, link, held, new):
    """What the log likelihood gains where two linked effects of a yes/no trait go from ``held`` to ``new``, by the members' ``curves``: one first and then the other, the mean of the two orders. A shift is where each is
    without the other, which adds its effect times their ``link``."""
    gained, places = 0.0, np.empty(LANES, dtype=np.float32)
    for one in range(2):
        own, shift, far, to = curves[one], shifts[one], held[one], new[one]
        now, before = shift + link * new[1 - one], shift + link * held[1 - one]
        # The last two places are the reference, where nothing is lost.
        places[0], places[1], places[2], places[3], places[4], places[5], places[6], places[7] = shift + to, shift + far, now + to, now, before + far, before, 0.0, 0.0
        write(places, 0, _lost_at(own, read(places, 0)))
        gained += np.float64(own[0]) * (to - far) - 0.5 * (np.float64(places[0]) - places[1] + places[2] - places[3] - places[4] + places[5])
    return gained


@compiled(nogil=True, error_model="numpy")
def _trade(table, load, linked, mates, partners, classes, prior, narrow, acts, chance, precise, unit, over, own_curves, start, own, per, lots, effect, node, moved, steps, way):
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
        if own_curves is None:
            change = step_j * at_j + step_i * at_i - 0.5 * (step_j * step_j * own[j] + step_i * step_i * own[i]) - step_i * step_j * link
        else:
            curves = own_curves[j], own_curves[i]
            shifts = curves[0][0] - (at_j + own[j] * held_j) - link * held_i, curves[1][0] - (at_i + own[i] * held_i) - link * held_j
            change = _bent_gain(curves, shifts, link, (held_j, held_i), (new_j, new_i))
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
def _slopes(rates, stretches, terms, least, own_curves, seen, sums):
    """``sums`` [numbers, members]: the sum over a law's nodes of what the visits have ``seen`` of them, each node's weight and its weight times h^2 / omega, times the slope of the node's own evidence. The
    evidence of variance v is -log(1 + v omega) / 2 + h^2 / omega share / 2, whose slope in log v is share (loss h^2 / omega - 1) / 2. Whatever the likelihood is, that is the mean of (b^2 / v - 1) / 2 over the effects
    b under the node: a yes/no trait's visits have seen it so."""
    nodes = terms.shape[2]
    for j in range(least.shape[0]):
        at, to, lost = j * KINDS * nodes, j * 2 * nodes, every(least[j])
        for number in range(rates.shape[0]):
            found = every(np.float32(0.0))
            for v in range(0, nodes, LANES):
                often, slope = read(seen, to + v), 0.5 * read(seen, to + nodes + v)
                if own_curves is None:
                    slope = read(terms, at + 2 * nodes + v) * ((lost + read(terms, at + nodes + v)) * slope - 0.5 * often)
                found = found + read(rates, number * nodes + v) * often + read(stretches, number * nodes + v) * slope
            sums[number, j] = total(found)


@compiled(nogil=True, error_model="numpy")
def _passes(table, close, load, lanes, linked, mates, partners, laws, t, size, own_curves, squares, noise, left, record, signs, products, k, before, passes, key, side, effect, sums):
    """The passes of a chain over a piece (``draw``), with its members' ``own_curves`` [members, ``BENT``] if its trait is a yes/no one, else None."""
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
    ways = np.empty((0 if own_curves is None else len(WAYS), nodes), dtype=np.float32)
    if own_curves is None:
        _lay_out(middle, classes, log_density, grid, acts, acting, resting, terms, least)
    else:
        _lay_own(middle, classes, log_density, grid, acts, acting, resting, terms)
    moved, way, node = np.zeros(members, dtype=np.float32), np.zeros(lanes, dtype=np.float32), np.zeros(members, dtype=np.int64)
    tally, seen = np.zeros((members, len(SUMS)), dtype=np.float32), np.zeros((members if numbers else 0, 2, nodes), dtype=np.float32)
    weights, upto, here, sizes = np.empty(nodes, dtype=np.float32), np.empty(nodes, dtype=np.float32), np.zeros(BLOCK, dtype=np.float32), np.empty(BLOCK, dtype=np.float32)
    steps, told, blocks = np.zeros(members, dtype=np.float32), np.empty((BLOCK, LANES), dtype=np.float32), -(-members // BLOCK)
    lots, state, seeds = np.empty((len(LOTS) - (own_curves is None), room), dtype=np.float32), np.empty(STATE, dtype=np.uint32), np.empty(LANES, dtype=np.int64)
    for lane in range(LANES):
        seeds[lane] = key + (lane << KEY)  # a key has the lower half of the bits
    begin(seeds, state)
    if own_curves is not None:
        _draw_lots(state, side, lots)
        _nodes_of(middle, classes, log_density, grid, acts, acting, resting, drawn, lots, upto, node)
    for turn in range(before + passes):
        _draw_lots(state, side, lots)
        for block in range(blocks):
            first, end = _border(members, block), _border(members, block + 1)
            taken = sizes[: end - first]
            _tell(table, first, end, steps, told, moved)
            _visit(first, close[first:end], terms, own_curves, ways, start, own, per, lots, turn >= before, drawn, node, moved, load, way, weights, upto, here, taken, tally, seen)
            _move_on(table, first, taken, moved)
            for r in range(end - first):
                steps[first + r] = taken[r]
                _towards(way, load, first + r, taken[r] * np.float32(1.0 / _UNIT))
        _trade(table, load, linked, mates, partners, classes, prior, narrow, acts, chance, precise, unit, over, own_curves, start, own, per, lots, drawn, node, moved, steps, way)
    if numbers:
        _slopes(rates, stretches, terms, least, own_curves, seen, sums[len(SUMS) :])
    for j in range(members):
        per_unit = 1.0 / unit[j]
        effect[j] = drawn[j] * per_unit
        sums[0, j], sums[1, j] = tally[j, 0] * per_unit, tally[j, 1] * per_unit * per_unit
        sums[2, j], sums[3, j] = tally[j, 2] * per_unit * per_unit, tally[j, 3] * unit[j]


@compiled(parallel=True, nogil=True, error_model="numpy")
def draw(products, record, signs, tables, among, loads, lanes, left, linked, ends, partners, laws, rows, curves, owner, covered, sizes, squares, noise, before, passes, keys, sides, effect, steps, found):
    """``before`` and ``passes`` Gibbs passes of each chain over a piece, trades after each, under the law of the chain's ``owner`` with its ``sizes`` added to all log
    variances: ``effect`` [chains, members] in place, the ``steps`` from what stands there, and in ``found`` [chains, ``SUMS`` and then the law's numbers, members]
    the sums of the ``passes``. ``loads`` with their ``lanes``, what is ``left`` (``_loads``) and who may trade (``links``) are by set of people's weights and covariates, and ``covered`` [traits] says
    which is a trait's. ``among`` [sets]: which of the ``tables`` [sets of weights, members, members] is that of its weights. ``rows`` and ``curves``: the yes/no traits' records (``bent``).
    Each chain takes the random numbers of its key, the normal ones times its side, 1 or -1 (``keys``, ``sides``)."""
    blocks = -(-record.shape[0] // BLOCK)
    close, choices = np.empty((lanes.shape[0], record.shape[0], BLOCK), dtype=np.float32), np.empty((lanes.shape[0], record.shape[0]), dtype=np.int64)
    for one in numba.prange(lanes.shape[0] * blocks):
        s, block = np.int64(one) // blocks, np.int64(one) % blocks
        first, end = _border(record.shape[0], block), _border(record.shape[0], block + 1)
        _close(tables[among[s]], loads[s], lanes[s], first, close[s, first:end])
        for j in range(first, end):
            choices[s, j] = _partner_count(partners[s, j])
    for k in numba.prange(effect.shape[0]):
        t = owner[k]
        s, mine = covered[t], effect[k]
        able = linked[ends[s] : ends[s + 1]]
        if rows[t] >= 0:
            _passes(
                tables[among[s]], close[s], loads[s], lanes[s], able, choices[s], partners[s], laws, t, sizes[k], curves[rows[t]], squares[k], noise[k], left[s], record, signs, products, k, before, passes, keys[k], sides[k],
                mine, found[k],
            )
        else:
            _passes(
                tables[among[s]], close[s], loads[s], lanes[s], able, choices[s], partners[s], laws, t, sizes[k], None, squares[k], noise[k], left[s], record, signs, products, k, before, passes, keys[k], sides[k],
                mine, found[k],
            )
        for j in range(mine.size):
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
