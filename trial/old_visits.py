"""The measured draws as they were."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import NamedTuple
import numba
import numpy as np
from sv_pgs.compiled import compiled
from sv_pgs.exponentials import exponential
from sv_pgs.piece_sweeps import _UNIT, _add_row, _largest, _nodes
from sv_pgs.yes_no_terms import CURVE

SUMS = ("mean", "square of the mean", "variance", "shift")


LINKED = 0.3


WORD = np.iinfo(np.uint64).bits


LANES = 8


_TERMS = ("level", "loss", "share", "root")


KINDS = len(_TERMS)


_LEAST = np.sqrt(np.finfo(np.float32).tiny)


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


_UNITS = ("an effect of 1", "a product of 1 with the residual", "the likelihood's peak")


_OF_LAW = ("log weight", "variance", "log density at no effect")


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
        if True:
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
