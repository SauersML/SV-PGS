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
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import fields, replace
from functools import cached_property
from typing import Any, NamedTuple

import numba
import numpy as np

from sv_pgs.compiled import compiled
from sv_pgs.dual_solve import BlockWork
from sv_pgs.host_kernels import launch
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.piece_sweeps import _BY_MODEL, _MEAN, _UNIT, PIECE, Part, PieceSweeps, _add_row, _Genotypes, _largest, _nodes, _Tables, row_sums, shares_of
from sv_pgs.shared_covariates import Adjusted
from sv_pgs.shared_rows import SharedRows
from sv_pgs.single_precision import _exponentials
from sv_pgs.yes_no_terms import (
    BEYOND, CURVE, NARROW, Asked, Reference, Terms, _end, _heights, _law_at, _leaning, _lost, _peak, _points, _together, _wide_masses, in_units, terms_of,
)

SUMS = ("mean", "square of the mean", "variance", "shift")
"""What the sums of a set are over its chains' passes over a member: of the conditional law's mean, its square, the variance and the shift h."""

LINKED = 0.3
"""Members with a correlation above this, beside the covariates, may trade places."""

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
def _drawn_node(weights, count, uniform):
    """A node by its weight: first which of the ``_LANES`` lanes, whose sums a processor makes at once, then which of its nodes."""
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
    left, lane = 0.0, 0
    for own in lanes:
        left += own
    left *= uniform
    while lane < _LANES - 1 and left >= lanes[lane]:
        left -= lanes[lane]
        lane += 1
    node = lane
    while node + _LANES < weights.shape[0] and left >= weights[node]:
        left -= np.float64(weights[node])
        node += _LANES
    return min(node, count - 1)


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


class _Own(NamedTuple):
    """The likelihoods that yes/no traits' records have by themselves, those of the members of one piece: ``which`` [traits] is a trait's row in the ``terms`` [rows, ``_OWN``, members], -1 for a measured one's."""

    which: np.ndarray
    terms: np.ndarray


_OWN = tuple(name for name in Terms._fields if name != "square")
"""What a member has beside its square."""


class Kin(NamedTuple):
    """Which chains have the effects that others pass on. Chain k's effect at a record is new, or comes from chains that it follows. A new effect that acts is passed on with the probability ``share`` [k], or
    private; one that doesn't act is always private. A new one acts with ``left`` [k] times its law's chance, since the rest is inherited. Whoever follows k, the chains ``who`` [``first`` [k] : ``first`` [k + 1]], has it times ``weight``. ``turns`` are the chains in the order in which they go
    through a piece, those before each of the ``ends`` side by side: none of them moves what another one reads."""

    turns: np.ndarray
    ends: np.ndarray
    first: np.ndarray
    who: np.ndarray
    weight: np.ndarray
    share: np.ndarray
    left: np.ndarray

    @classmethod
    def none(cls, chains: int) -> Kin:
        """Every chain for itself."""
        return cls(np.arange(chains), np.array([0, chains]), np.zeros(chains + 1, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0), np.zeros(chains), np.ones(chains))

    @classmethod
    def of(cls, follows: np.ndarray, share: np.ndarray, left: np.ndarray) -> Kin:
        """``follows`` [chains, chains]: how much of what the second one passes on the first one has."""
        chains = follows.shape[0]
        who, by = np.nonzero(follows.T)[::-1]
        first = np.concatenate([[0], np.cumsum(np.bincount(by, minlength=chains))])
        waiting, turns, ends = np.argsort(-np.diff(first), kind="stable").tolist(), list[int](), [0]
        while waiting:
            touched, waits = np.zeros(chains, dtype=np.bool_), list[int]()
            for chain in waiting:
                own = [chain, *who[first[chain] : first[chain + 1]]]
                if touched[own].any():
                    waits.append(chain)
                else:
                    touched[own] = True
                    turns.append(chain)
            waiting = waits
            ends.append(len(turns))
        return cls(np.array(turns, dtype=np.int64), np.array(ends), first, who, follows[who, by], *(np.asarray(own, dtype=np.float64) for own in (share, left)))


class _Beside(NamedTuple):
    """What a chain reads and moves of those that follow it, at a piece: ``_draw``'s, and of every chain its ``roots``, the correlations with its steps so far, ``moved`` and ``way``, and the part of its effects
    that is ``inherited`` [chains, members]; ``units`` [rows of ``which``, ``CURVE``, members]: the yes/no traits' likelihoods in their units."""

    products: np.ndarray
    record: np.ndarray
    signs: np.ndarray
    tables: np.ndarray
    among: np.ndarray
    loads: np.ndarray
    lanes: np.ndarray
    owner: np.ndarray
    covered: np.ndarray
    which: np.ndarray
    squares: np.ndarray
    units: np.ndarray
    roots: np.ndarray
    moved: np.ndarray
    way: np.ndarray
    inherited: np.ndarray


def all_measured(traits: int, members: int) -> _Own:
    """That none of the ``traits`` is a yes/no one."""
    return _Own(np.full(traits, -1, dtype=np.int64), np.empty((0, len(_OWN), members), dtype=np.float32))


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
    """As many proposals as members have a partner: two linked ones trade their effects and nodes."""
    for _proposal in range(linked.shape[0]):
        j = linked[np.random.randint(linked.shape[0])]
        i = _partner(partners[j], np.random.randint(_partner_count(partners[j])))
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
        if change >= 0.0 or np.random.random() < np.exp(change):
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


@compiled(nogil=True, error_model="numpy", fastmath={"reassoc", "contract"})
def _weigh_own(line, mass, close, pull, bend, share, square, shift, tight, centre, weights, lines, powers, exponents, more, tighter):
    """The ``weights`` of a yes/no trait's narrow nodes and then of its points, their sum, and the effect's mean and variance under them, in its unit; then the slope at no effect, and the logarithm of what
    the weights are divided by, where no effect has the likelihood 1. ``close`` [2, nodes]: the log weights of the narrow nodes, -inf for the others, and their variances. The effect has the mean ``centre``
    and the variance ``tight`` times its own under a narrow node. ``more`` and ``tighter``: what other traits add to the slope and to the curvature (``_heard``)."""
    nodes, one, half = close.shape[1], np.float32(1.0), np.float32(0.5)
    slope, curvature = _leaning(shift, bend, share, square)
    steep, bent = np.float32(pull - slope + more), np.float32(curvature + tighter)
    for node in range(nodes):
        tight[node] = one / (one + close[1, node] * bent)
        centre[node] = close[1, node] * tight[node] * steep
        weights[node] = close[0, node] + half * steep * centre[node]
    if line.shape[0]:
        heights = weights[nodes:]
        _heights(line, np.float32(shift), np.float32(pull), np.float32(bend), np.float32(share), np.float32(square), heights, lines, powers, exponents)
        base = heights[line.shape[0] // 2]
        for p in range(line.shape[0]):
            heights[p] += mass[p] - base
        if tighter > 0.0:
            for p in range(line.shape[0]):
                heights[p] += line[p] * (np.float32(more) - half * np.float32(tighter) * line[p])
    peak = _largest(weights)
    for at in range(weights.shape[0]):
        weights[at] -= peak
    _exponentials(weights, powers)
    total = middle = spread = np.float32(0.0)
    for node in range(nodes):
        weights[node] *= np.sqrt(tight[node])
        total += weights[node]
        middle += weights[node] * centre[node]
    for p in range(line.shape[0]):
        total += weights[nodes + p]
        middle += weights[nodes + p] * line[p]
    middle /= total
    for node in range(nodes):
        away = centre[node] - middle
        spread += weights[node] * (away * away + close[1, node] * tight[node])
    for p in range(line.shape[0]):
        away = line[p] - middle
        spread += weights[nodes + p] * away * away
    return np.float64(total), np.float64(middle), np.float64(spread / total), steep, np.float64(peak)


@compiled(nogil=True, fastmath={"contract"})
def _count_own(weights, often, tight, centre, steep, seen):
    """seen[0] += the weights, and seen[1] += those of the narrow nodes times the slope of each one's own evidence in its log variance."""
    one, half = np.float32(1.0), np.float32(0.5)
    for at in range(weights.shape[0]):
        seen[0, at] += weights[at] * often
    for node in range(tight.shape[0]):
        seen[1, node] += weights[node] * often * half * (tight[node] * (one + steep * centre[node]) - one)


@compiled(nogil=True, error_model="numpy")
def _stands(beside, f, j):
    """Where the effect of chain f at a member stands, in units from the reference, and how many of its units an effect of 1 is."""
    curve, covers = beside.units[beside.which[beside.owner[f]]], beside.covered[beside.owner[f]]
    size = np.sqrt(max(beside.squares[f, j], _LEAST) / curve[3, j])
    pull = _pull(j, f, beside.products, beside.record, beside.signs, beside.roots[f], beside.loads[covers], beside.moved[f], beside.way[f, : beside.lanes[covers]])
    return curve[0, j] / curve[3, j] - pull * size / beside.squares[f, j], size


@compiled(nogil=True, error_model="numpy")
def _heard(kin, beside, k, j, held, size, places, sizes):
    """What the followers of chain k say about an effect that it passes on: the slope and the curvature of their log likelihoods at none, in its own unit, of which an effect of 1 is ``size``. It passes on
    ``held`` now. ``places`` and ``sizes`` [followers]: where each stands without it, and how many of its units one of k's is, 0 where nobody of its people has the record."""
    steep = tighter = 0.0
    for at in range(kin.first[k], kin.first[k + 1]):
        n, f = at - kin.first[k], kin.who[at]
        sizes[n] = 0.0
        if beside.squares[f, j] > 0.0:
            curve = beside.units[beside.which[beside.owner[f]]]
            place, unit = _stands(beside, f, j)
            sizes[n] = kin.weight[at] * unit / size
            places[n] = place - sizes[n] * held
            slope, curvature = _leaning(places[n], curve[1, j], curve[2, j], curve[3, j])
            steep += sizes[n] * (curve[0, j] - slope)
            tighter += sizes[n] * sizes[n] * curvature
    return steep, tighter


@compiled(nogil=True, error_model="numpy")
def _among_followers(kin, beside, k, curve):
    """The ``curve`` of chain k in smaller units: with the likelihoods of its followers, wherever they stand, it has no peak narrower than one of these either."""
    found, own = np.empty(curve.shape), beside.squares[k]
    for j in range(curve.shape[1]):
        more = 1.0
        for at in range(kin.first[k], kin.first[k + 1]):
            f = kin.who[at]
            if own[j] > 0.0:
                more += kin.weight[at] ** 2 * (beside.squares[f, j] / beside.units[beside.which[beside.owner[f]]][3, j]) / (own[j] / curve[3, j])
        root = np.sqrt(more)
        found[0, j], found[1, j], found[2, j], found[3, j] = curve[0, j] / root, curve[1, j] / root, curve[2, j], curve[3, j] / more
    return found


@compiled(nogil=True, error_model="numpy")
def _pulled(kin, beside, k, j, places, sizes):
    """How much the followers' log likelihoods can win at most by an effect that is passed on, from the ``places`` where they stand without it (``_heard``) or from no effect at all, and how far out it then is."""
    gain = away = 0.0
    for at in range(kin.first[k], kin.first[k + 1]):
        n = at - kin.first[k]
        if sizes[n] != 0.0:
            curve = beside.units[beside.which[beside.owner[kin.who[at]]]]
            peak, most = _peak(curve[0, j], curve[1, j], curve[2, j], curve[3, j]), 0.0
            for start in (0.0, places[n]):
                most = max(most, curve[0, j] * (peak - start) - _lost(peak, curve[1, j], curve[2, j], curve[3, j]) + _lost(start, curve[1, j], curve[2, j], curve[3, j]))
                away = max(away, abs((peak - start) / sizes[n]))
            gain += most
    return gain, away


@compiled(nogil=True, error_model="numpy")
def _bent(kin, beside, k, j, far, places, sizes):
    """By how much the followers' log likelihoods of an effect ``far`` that is passed on differ from the parabolas of ``_heard``."""
    found = 0.0
    for at in range(kin.first[k], kin.first[k + 1]):
        n = at - kin.first[k]
        if sizes[n] != 0.0:
            curve, own = beside.units[beside.which[beside.owner[kin.who[at]]]], sizes[n] * far
            slope, curvature = _leaning(places[n], curve[1, j], curve[2, j], curve[3, j])
            found -= _lost(places[n] + own, curve[1, j], curve[2, j], curve[3, j]) - _lost(places[n], curve[1, j], curve[2, j], curve[3, j]) - own * (slope + 0.5 * curvature * own)
    return found


@compiled(nogil=True, error_model="numpy")
def _found_under(far, acts, log_weight, variance):
    """A draw of the node under which an effect that acts lies, -1 for the wide ones."""
    best, found = -np.inf, -1
    for m in range(-1, variance.shape[0]):
        if m < 0 or (acts[m] and variance[m] <= NARROW):
            height = _law_at(far, m, log_weight, variance) - np.log(-np.log(np.random.random()))
            if height > best:
                best, found = height, m
    return found


@compiled(nogil=True)
def _hand_on(kin, beside, k, j, step):
    """What chain k passes on at a member has gone a ``step``."""
    for at in range(kin.first[k], kin.first[k + 1]):
        f, own = kin.who[at], kin.weight[at] * step
        covers = beside.covered[beside.owner[f]]
        beside.inherited[f, j] += own
        _step(j, own, beside.roots[f], beside.tables[beside.among[covers]], beside.loads[covers], beside.moved[f], beside.way[f, : beside.lanes[covers]])


@compiled(nogil=True, error_model="numpy")
def _heard_of_trade(kin, beside, k, j, i, from_j, from_i, to_j, to_i):
    """The followers' log likelihoods after chain k passes on ``to_j`` and ``to_i`` at two linked members, less those now, with ``from_j`` and ``from_i``. A follower none of whose people has one of the two
    allows no trade."""
    found = 0.0
    for at in range(kin.first[k], kin.first[k + 1]):
        f, weight = kin.who[at], kin.weight[at]
        if beside.squares[f, j] <= 0.0 or beside.squares[f, i] <= 0.0:
            return -np.inf
        covers = beside.covered[beside.owner[f]]
        curve, load, lanes = beside.units[beside.which[beside.owner[f]]], beside.loads[covers], beside.lanes[covers]
        (place_j, size_j), (place_i, size_i) = _stands(beside, f, j), _stands(beside, f, i)
        link = beside.roots[f, i] * beside.roots[f, j] * (beside.tables[beside.among[covers]][j, i] * _UNIT - _along(load[j], load[i, :lanes]))
        link_j, link_i = link * size_j / beside.squares[f, j] / size_i, link * size_i / beside.squares[f, i] / size_j
        far_j, far_i = weight * from_j * size_j, weight * from_i * size_i
        shift_j, shift_i = place_j - far_j - link_j * far_i, place_i - far_i - link_i * far_j
        found += _together(curve, j, i, shift_j, shift_i, link_j, link_i, weight * to_j * size_j, weight * to_i * size_i)
        found -= _together(curve, j, i, shift_j, shift_i, link_j, link_i, far_j, far_i)
    return found


@compiled(nogil=True, error_model="numpy")
def _trade_own(products, k, record, signs, table, load, linked, partners, curve, law, root, size, per, effect, node, moved, way, kin, beside, passed):
    """``_trade`` for a yes/no trait. The densities are those of the effects under their narrow nodes, or under all wide ones together. An effect of a node that is narrow for one of the two records and
    not for the other stays where it is. One that is ``passed`` on is so at the other record too."""
    for _proposal in range(linked.shape[0]):
        j = linked[np.random.randint(linked.shape[0])]
        i = _partner(partners[j], np.random.randint(_partner_count(partners[j])))
        a, b = node[j], node[i]
        if (a >= 0 and law[i, 1, a] > NARROW) or (b >= 0 and law[j, 1, b] > NARROW):
            continue
        link = root[i] * root[j] * (table[j, i] * _UNIT - _along(load[j], load[i, : way.shape[0]]))
        sign, link_j, link_i = 1.0 if link > 0.0 else -1.0, link * per[j] / size[i], link * per[i] / size[j]
        held_j, held_i = np.float64(effect[j]), np.float64(effect[i])
        at_j, at_i = _pull(j, k, products, record, signs, root, load, moved, way), _pull(i, k, products, record, signs, root, load, moved, way)
        far_j, far_i, new_j, new_i = held_j * size[j], held_i * size[i], sign * held_i * size[j], sign * held_j * size[i]
        shift_j = curve[0, j] / curve[3, j] - at_j * per[j] - far_j - link_j * far_i
        shift_i = curve[0, i] / curve[3, i] - at_i * per[i] - far_i - link_i * far_j
        change = _together(curve, j, i, shift_j, shift_i, link_j, link_i, new_j, new_i) - _together(curve, j, i, shift_j, shift_i, link_j, link_i, far_j, far_i)
        change += _law_at(new_j, b, law[j, 0], law[j, 1]) + _law_at(new_i, a, law[i, 0], law[i, 1])
        change -= _law_at(far_j, a, law[j, 0], law[j, 1]) + _law_at(far_i, b, law[i, 0], law[i, 1])
        from_j, from_i, to_j, to_i = passed[j] * held_j, passed[i] * held_i, sign * passed[i] * held_i, sign * passed[j] * held_j
        hands_on = kin.first[k] < kin.first[k + 1] and (passed[j] or passed[i])
        if hands_on:
            change += _heard_of_trade(kin, beside, k, j, i, from_j, from_i, to_j, to_i)
        if change >= 0.0 or np.random.random() < np.exp(change):
            if hands_on:
                _hand_on(kin, beside, k, j, to_j - from_j)
                _hand_on(kin, beside, k, i, to_i - from_i)
            effect[j], effect[i], node[j], node[i] = sign * held_i, sign * held_j, b, a
            passed[j], passed[i] = passed[i], passed[j]
            _step(j, sign * held_i - held_j, root, table, load, moved, way)
            _step(i, sign * held_j - held_i, root, table, load, moved, way)


@compiled(nogil=True, error_model="numpy")
def _own_passes(
    products, k, record, signs, table, load, linked, partners, squares, curve, classes, log_density, grid, acts, log_scale, acting, resting, rates, stretches, before, passes, root,
    effect, moved, way, sums, kin, beside, passed,
):
    """The passes of a yes/no trait's chain (``_draw``). An effect lies under one of the narrow nodes, ``node``, or at a point of all wide ones together, -1. The points are the same for all members; each
    goes only as far out as its own law and likelihood, beside what the others are now or without them. ``size``: how many of a member's units its effect of 1 is, and ``per`` how many units a product of 1 with the residuals shifts it.

    Where other chains follow, an effect that acts is private, and its followers don't know of it, or it is ``passed`` on. Then their likelihoods count too, as parabolas in the draw, and it is taken by the
    ratio of what they really are. The mean is that of the draw and what the state after it is beside the drawn one. The variance that doesn't act is never wide (``_wide_masses``)."""
    members, count, numbers = effect.shape[0], grid.shape[1], rates.shape[0]
    share, followers = kin.share[k], kin.first[k + 1] - kin.first[k]
    nodes, summed = -(-count // _LANES) * _LANES, sums.shape[0] - numbers
    size, per, widest, node = np.empty(members), np.empty(members), np.zeros(members), np.zeros(members, dtype=np.int64)
    law, close, reach, ends = np.empty((members, 2, count)), np.zeros((members, 2, nodes), dtype=np.float32), 0.0, np.zeros(members)
    common = np.full((members if followers else 0, 2, nodes), -np.inf, dtype=np.float32)  # ``close`` of an effect that is passed on
    places, sizes, related = np.empty(followers), np.empty(followers), beside.inherited.shape[0] > 0
    if followers:
        curve = _among_followers(kin, beside, k, curve)
    for j in range(members):
        size[j] = np.sqrt(max(squares[j], _LEAST) / curve[3, j])
        per[j] = size[j] / squares[j] if squares[j] > 0.0 else 0.0
        close[j, 0] = -np.inf
        for m in range(count):
            law[j, 0, m] = _worth(log_density[classes[j]], acts, acting[j], resting[j], m) + (np.log1p(-share) if followers and acts[m] else 0.0)
            law[j, 1, m] = np.exp(log_scale[j] + grid[classes[j], m]) * size[j] * size[j]
            if law[j, 1, m] <= NARROW:
                close[j, 0, m], close[j, 1, m] = law[j, 0, m], law[j, 1, m]
            else:
                widest[j] = max(widest[j], law[j, 1, m])
        if followers:
            common[j, 1] = close[j, 1]
            for m in range(count):
                if acts[m]:
                    common[j, 0, m] = close[j, 0, m]
        if squares[j] > 0.0:
            shift = curve[0, j] / curve[3, j] - _pull(j, k, products, record, signs, root, load, moved, way) * per[j] - np.float64(effect[j]) * size[j]
            peak = _peak(curve[0, j], curve[1, j], curve[2, j], curve[3, j])
            for start in (0.0, shift):
                reach, ends[j] = max(reach, abs(peak - start)), max(ends[j], _end(start, peak, curve[0, j], curve[1, j], curve[2, j], curve[3, j], widest[j]))
            if followers:
                _heard(kin, beside, k, j, np.float64(effect[j]) * size[j] if passed[j] else 0.0, size[j], places, sizes)
                gain, away = _pulled(kin, beside, k, j, places, sizes)
                reach, ends[j] = max(reach, away), np.sqrt(ends[j] * ends[j] + 2.0 * gain * widest[j])
    far, apart = _points(reach + BEYOND, np.max(ends))
    middle = far.shape[0] - 1
    line, first, points = np.empty(2 * middle + 1, dtype=np.float32), np.empty(members, dtype=np.int64), np.empty(members, dtype=np.int64)
    for p in range(middle + 1):
        line[middle + p], line[middle - p] = far[p], -far[p]
    mass, slopes = np.empty((members, line.shape[0]), dtype=np.float32), np.empty((members, numbers, line.shape[0]), dtype=np.float32)
    for j in range(members):
        half = 0
        while half < middle and far[half] < ends[j]:
            half += 1
        first[j], points[j] = middle - half, 2 * half + 1 if widest[j] > 0.0 else 0
        if points[j]:
            here = slice(first[j], first[j] + points[j])
            _wide_masses(far, apart, half, law[j, 0], law[j, 1], rates, stretches, mass[j, here], slopes[j, :, here])
    longest = -(-(nodes + line.shape[0]) // _LANES) * _LANES
    weights, lines, powers = np.empty(longest, dtype=np.float32), np.empty(longest, dtype=np.float32), np.empty(longest, dtype=np.float32)
    exponents, tight, centre = np.empty(longest, dtype=np.int32), np.empty(nodes, dtype=np.float32), np.empty(nodes, dtype=np.float32)
    seen = np.zeros((members if numbers else 0, 2, longest), dtype=np.float32)
    others, tight_there, centre_there = np.empty(longest, dtype=np.float32), np.empty(nodes, dtype=np.float32), np.empty(nodes, dtype=np.float32)
    if followers:
        for j in np.flatnonzero(passed):  # it may be kept before it is drawn here
            node[j] = _found_under(np.float64(effect[j]) * size[j], acts, law[j, 0], law[j, 1])
    for turn in range(before + passes):
        for j in range(members):
            held, whole = np.float64(effect[j]), nodes + points[j]
            at = _pull(j, k, products, record, signs, root, load, moved, way)
            shift, here = curve[0, j] / curve[3, j] - at * per[j] - held * size[j] if squares[j] > 0.0 else 0.0, slice(first[j], first[j] + points[j])
            total, mean, spread, steep, peak = _weigh_own(
                line[here], mass[j, here], close[j], curve[0, j], curve[1, j], curve[2, j], curve[3, j], shift, tight, centre, weights[:whole], lines, powers, exponents, 0.0, 0.0,
            )
            chance, was = 0.0, passed[j]
            if followers and squares[j] > 0.0 and acting[j] > -np.inf:
                more, tighter = _heard(kin, beside, k, j, held * size[j] if was else 0.0, size[j], places, sizes)
                total_there, mean_there, spread_there, steep_there, peak_there = _weigh_own(
                    line[here], mass[j, here], common[j], curve[0, j], curve[1, j], curve[2, j], curve[3, j], shift, tight_there, centre_there, others[:whole], lines, powers, exponents, more, tighter,
                )
                odds = np.log(share / (1.0 - share)) + peak_there - peak + np.log(total_there / total)
                chance = 1.0 / (1.0 + np.exp(min(-odds, 700.0)))
            goes = chance > 0.0 and np.random.random() < chance
            if chance > 0.0:
                if turn >= before and numbers:
                    _count_own(weights[:whole], np.float32((1.0 - chance) / total), tight, centre, steep, seen[j])
                    _count_own(others[:whole], np.float32(chance / total_there), tight_there, centre_there, steep_there, seen[j])
                of_both = (1.0 - chance) * mean + chance * mean_there
                spread = (1.0 - chance) * (spread + (mean - of_both) ** 2) + chance * (spread_there + (mean_there - of_both) ** 2)
                mean = of_both
            elif turn >= before and numbers:
                _count_own(weights[:whole], np.float32(1.0 / total), tight, centre, steep, seen[j])
            if turn >= before and not related:
                sums[0, j] += mean / size[j]
                sums[1, j] += mean / size[j] * mean / size[j]
                sums[2, j] += spread / size[j] / size[j]
                sums[3, j] += at + squares[j] * held
            filled, own, lean, middle_of = -(-whole // _LANES) * _LANES, others if goes else weights, tight_there if goes else tight, centre_there if goes else centre
            own[whole:filled] = 0.0
            chosen = _drawn_node(own[:filled], whole, np.random.random())
            if chosen < nodes:
                under, new = chosen, np.float64(middle_of[chosen]) + np.sqrt(np.float64(close[j, 1, chosen]) * np.float64(lean[chosen])) * np.random.standard_normal()
            else:
                under, new = -1, np.float64(line[first[j] + chosen - nodes])
            taken = True
            if chance > 0.0 and (goes or was):
                gain = (_bent(kin, beside, k, j, new, places, sizes) if goes else 0.0) - (_bent(kin, beside, k, j, held * size[j], places, sizes) if was else 0.0)
                taken = gain >= 0.0 or np.random.random() < np.exp(gain)
            if taken:
                node[j], effect[j] = under, new / size[j]
                _step(j, np.float64(effect[j]) - held, root, table, load, moved, way)
                if related:
                    passed[j] = goes if followers else (under < 0 or acts[under]) and np.random.random() < share
                    if followers and (was or passed[j]):
                        _hand_on(kin, beside, k, j, passed[j] * np.float64(effect[j]) - was * held)
            if turn >= before and related:
                # What the draw is expected to be, and how far the state is from it.
                expected, drawn, stands, inherited = mean / size[j], new / size[j], np.float64(effect[j]), beside.inherited[k, j]
                sums[0, j] += inherited + expected + (stands - drawn)
                sums[1, j] += (inherited + expected) ** 2 + (inherited + stands) ** 2 - (inherited + drawn) ** 2
                sums[2, j] += spread / size[j] / size[j]
                sums[3, j] += at + squares[j] * held
        _trade_own(products, k, record, signs, table, load, linked, partners, curve, law, root, size, per, effect, node, moved, way, kin, beside, passed)
    for number in range(numbers):
        for j in range(members):
            found = 0.0
            for m in range(count):
                found += rates[number, m] * np.float64(seen[j, 0, m]) + stretches[number, m] * np.float64(seen[j, 1, m])
            for p in range(points[j]):
                found += np.float64(slopes[j, number, first[j] + p]) * np.float64(seen[j, 0, nodes + p])
            sums[summed + number, j] = found


@compiled(nogil=True)
def _inherit(kin, effect, passed, inherited):
    """What every chain has from those that it follows."""
    inherited[:] = 0.0
    for k in range(kin.first.shape[0] - 1):
        for at in range(kin.first[k], kin.first[k + 1]):
            into, weight = inherited[kin.who[at]], kin.weight[at]
            for j in range(effect.shape[1]):
                if passed[k, j]:
                    into[j] += weight * np.float64(effect[k, j])


@compiled(parallel=True, nogil=True, error_model="numpy")
def _draw(
    products, record, signs, tables, among, loads, lanes, left, linked, ends, partners, laws, own, owner, covered, sizes, squares, noise, before, passes, keys, effect, steps, found, kin, passed, handed,
):
    """``before`` and ``passes`` Gibbs passes of every chain over a piece, trades after each, under the law of the chain's ``owner`` with its ``sizes`` added to all log
    variances: ``effect`` [chains, members] in place, the ``steps`` from what stands there, and in ``found`` [chains, ``SUMS`` and then the law's numbers, members]
    the sums of the ``passes``. ``loads`` with their ``lanes``, what is ``left`` (``_loads``) and who may trade (``links``) are by set of people's weights and covariates, and ``covered`` [traits] says
    which is a trait's. ``among`` [sets]: which of the ``tables`` [sets of weights, members, members] is that of its weights. ``own``: the likelihoods of the yes/no traits' records.

    Of chains that are ``kin``, ``effect`` is what is new in them, and ``passed`` [chains, members] says where it is passed on, in place too. The ``steps`` and the sums are those of all that a chain has, and
    ``handed`` [chains, members] the steps of what it passes on."""
    numbers, (chains, members) = laws.rates.shape[1], effect.shape
    summed = found.shape[1] - numbers
    units, roots = np.empty((own.terms.shape[0], len(CURVE), members)), np.empty((chains, members))
    moved_of, way_of = np.zeros((chains, members), dtype=np.float32), np.zeros((chains, np.max(lanes)), dtype=np.float32)
    inherited = np.zeros((chains if np.any(kin.share > 0.0) else 0, members))  # with no row where nobody passes anything on
    for row in numba.prange(units.shape[0]):
        in_units(own.terms[row], units[row])
    for one in numba.prange(chains):
        k = np.int64(one)
        roots[k] = signs * np.sqrt(squares[k] / left[covered[owner[k]]])
    _inherit(kin, effect, passed, inherited)
    if inherited.shape[0]:
        steps += inherited
        handed[:] = -effect * passed
    beside = _Beside(products, record, signs, tables, among, loads, lanes, owner, covered, own.which, squares, units, roots, moved_of, way_of, inherited)
    for turn_of in range(kin.ends.shape[0] - 1):
        for one in numba.prange(kin.ends[turn_of], kin.ends[turn_of + 1]):
            k = kin.turns[one]
            np.random.seed(keys[k])
            t, s = owner[k], noise[k]
            table = tables[among[covered[t]]]
            count = laws.counts[t]
            mine, sums, load, root = effect[k], found[k], loads[covered[t]], roots[k]
            moved, way = moved_of[k], way_of[k, : lanes[covered[t]]]
            classes, log_density, grid, acts, log_scale = laws.classes[t], laws.log_density[t], laws.grid[t], laws.acts[t], laws.log_scale[t] + sizes[k]
            acting, resting = np.log(laws.acting[t] * kin.left[k]), np.log1p(-laws.acting[t] * kin.left[k])
            able, mates = linked[ends[covered[t]] : ends[covered[t] + 1]], partners[covered[t]]
            sums[:] = 0.0
            if own.which[t] >= 0:
                _own_passes(
                    products, k, record, signs, table, load, able, mates, squares[k], units[own.which[t]], classes, log_density[:, :count], grid[:, :count], acts, log_scale, acting,
                    resting, laws.rates[t], laws.stretches[t], before, passes, root, mine, moved, way, sums, kin, beside, passed[k],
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
                        chosen = _drawn_node(weights, count, np.random.random())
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
    # What a chain inherits is added up anew from the effects as they are held: the steps along the way were rounded.
    _inherit(kin, effect, passed, inherited)
    for one in numba.prange(chains):
        k = np.int64(one)
        for j in range(members):
            steps[k, j] = np.float64(effect[k, j]) - steps[k, j]
        if inherited.shape[0]:
            for j in range(members):
                steps[k, j] += inherited[k, j]
                handed[k, j] += passed[k, j] * np.float64(effect[k, j])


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
    spread = (codes.back_squared(counted) - np.square(codes.back(counted)) / count)[:, 0]
    varies = spread > count * np.finfo(np.float64).eps
    loads = codes.back(np.sqrt(counted) * directions) * np.where(varies, 1.0 / np.sqrt(np.where(varies, spread, 1.0)), 0.0)[:, None]
    # A member that the covariates explain altogether has squares of about 0, and so no pull on the others, whatever is left of it here.
    left = np.maximum(1.0 - np.square(loads).sum(axis=1), _UNIT)
    return loads[genotypes.record].astype(np.float32), left[genotypes.record]


def chains_of(part: Part, count: int) -> Part:
    """``count`` chains of each of ``part``'s models, one model's after the other's. What has an entry for each model is shared, for chains only read it."""
    models = np.repeat(np.arange(len(part.pieces)), count)
    return Part(**{
        own.name: tuple(getattr(part, own.name)[model] for model in models) if own.name in _BY_MODEL else getattr(part, own.name)[models] for own in fields(Part)
    })


def chains_bytes(chains: int, members: int, samples: int, nodes: int, numbers: int = 0) -> int:
    """The host's bytes of ``chains``, beside the laws they share and the sums of their sets. Each holds its effects, of every person its weight, image and carried residual in single
    and its mask and residual in double precision, for the moment in which a read begins the weighted residual twice more (while the chains are made it is less), and what it finds at a piece, also for ``numbers`` of the
    law. The piece's terms under each node, and what was seen of the nodes, are there once for each processor."""
    single, double, piece = np.dtype(np.float32).itemsize, np.dtype(np.float64).itemsize, min(PIECE, members)
    of_people = single * len(("weight", "image", "carried")) + double * len(("mask", "residual", "weighted", "weighted by person"))
    at_piece = double * (len(SUMS) + numbers + len(("square", "step", "effect")))
    on_processor = single * (_KINDS + 2) * (nodes + _LANES)
    return chains * (single * members + of_people * samples + at_piece * piece) + min(chains, numba.get_num_threads()) * on_processor * piece


def averaging_bytes(sets: int, members: int) -> int:
    """The host's bytes of the sums of ``sets`` of chains, which at the end stand beside their averages and the visits these are divided by."""
    return np.dtype(np.float64).itemsize * sets * (len(("sums", "averages")) * len(SUMS) + 1) * members


def explained_bytes(members: int, covariates: int) -> int:
    """The host's bytes of what one set of ``covariates`` explains of each member (``_loads``), the loads filled up to whole lanes, and of who may trade places beside it (``links``)."""
    row = np.dtype(np.int64).itemsize + np.dtype(np.uint64).itemsize * -(-min(PIECE, members) // _WORD)
    return members * (np.dtype(np.float32).itemsize * -(-covariates // _LANES) * _LANES + np.dtype(np.float64).itemsize + row)


_HELD = ("effect", "sums", "sizes", "visits")


def one_read(source: Any, wanted: list[tuple[PieceSweeps, np.ndarray]]) -> BlockWork:
    """A sweep of each of ``wanted`` at its noise, all in one read of the genotypes."""
    for sweeps, noise in wanted:
        sweeps.begin(noise)

    def block(start: int, _stop: int, tile: Any, _shared: dict, _rows: dict) -> None:
        for sweeps, _noise in wanted:
            sweeps.step(start, tile)

    return BlockWork(block=block, answers=lambda: [sweeps.end() for sweeps, _noise in wanted], in_order=True)


class _Weighed:
    """What the members have by people's ``weights`` [n] in a trait and by its covariates, made piece by piece as reads come by: the ``tables`` of correlations, how much of each member the covariates
    explain (``_loads``), and who may trade places beside them (``links``)."""

    def __init__(self, tables: _Tables, weights: np.ndarray, adjusted: Adjusted, members: int) -> None:
        self.tables, self.weights, self.everybody, self._directions = tables, weights, adjusted.everybody, adjusted.directions_among(weights)
        self.lanes, broker = -(-self._directions.shape[1] // _LANES) * _LANES, current_broker()
        if broker is not None:
            broker.reserve(HOST, explained_bytes(members, self.lanes), "what covariates explain of each record, and its partners beside them").release_with(self)
        self.load, self.left = np.zeros((members, self.lanes), dtype=np.float32), np.empty(members)
        self.links: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def at(self, number: int, here: slice, genotypes: _Genotypes) -> np.ndarray:
        """The table of the piece ``number``, whose members' loads and partners are there afterwards too."""
        table = self.tables.of(number, genotypes.codes, genotypes.record).table
        if number not in self.links:
            load, self.left[here] = _loads(genotypes, self._directions, self.weights)
            self.load[here, : load.shape[1]], self.links[number] = load, links([_beside(table, load, self.left[here])])
        return table


class PieceChains(PieceSweeps):
    """The models of ``parts`` as chains, each from the means its ``Part`` holds: ``begin``, ``step`` and ``end`` as for sweeps, at ``end`` the residuals alone.

    ``names`` [chains, 2]: each one's trait and its number among the trait's chains. With the ``seed`` they alone decide its random numbers, so a trait's chains are the same to
    the bit whatever stands beside them. ``adjusted``: each trait's covariates, the traits in rising order. All that is told of members is in the fit's own order, whichever pieces they are in. ``sets``: the set of sums that each adds to. At a visit a chain goes ``before`` times through a piece's members and then ``passes`` times
    more, which count. ``laws`` [trait]: at first the ``Part``'s, with an entry for the slope in each of ``numbers`` once a law has rates; they may be others at every read.

    ``yes_no`` [trait]: what the likelihood of each yes/no trait is written about at first. Its ``Part`` has the weights, factors and residuals of this ``Reference``. Its squares come from the reads.

    All chains that read from one ``source`` have the tables together where their people have the same weights, whichever fit they belong to; with the same covariates also what these explain of each
    record and the partners beside them (``_Weighed``)."""

    _KEPT_IN = np.float32

    def __init__(
        self, source: Any, group: np.ndarray, sign: np.ndarray, adjusted: Sequence[Adjusted], parts: Sequence[Part], *, names: np.ndarray, sets: Sequence[int], passes: int, seed: int,
        before: int = 0, numbers: int = 0, yes_no: Mapping[int, Reference] | None = None,
    ) -> None:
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
        self.effect = np.stack([own[_MEAN, place].astype(np.float32) for own in state.held])
        self.sizes = np.zeros(self.model_count)
        self.visits = np.zeros((int(self._sets.max()) + 1, len(self._pieces.bounds) - 1), dtype=np.int64)
        self._gather: Callable[[int, np.ndarray, np.ndarray], None] | None = None
        self._before, self._passes, self._numbers, self._seed, self.reads = before, passes, numbers, seed, 0
        self._adjusted, self._weighed = list(adjusted), list[_Weighed]()
        self._by_trait: list[_Weighed | None] = [None] * traits.size
        self._about, members, broker = dict(yes_no or {}), self.effect.shape[1], current_broker()
        self._told = {trait: set[int]() for trait in self._about}  # the pieces whose records have said what they have to about it
        self._asked = dict[int, Asked]()  # while there are others
        if broker is not None and self._about:
            of_member = np.dtype(np.float32).itemsize * len(_OWN) + np.dtype(np.float64).itemsize
            broker.reserve(HOST, len(self._about) * members * of_member, "the likelihoods that a yes/no trait's records have by themselves").release_with(self)
        self._own = {trait: np.zeros((len(_OWN), members), dtype=np.float32) for trait in self._about}
        self._kin, self._follows = Kin.none(self.model_count), np.zeros((self.model_count,) * 2)
        self.passed, self.handed = np.zeros((0, members), dtype=np.bool_), np.zeros((0, 0), dtype=np.float32)
        squares = {trait: np.zeros(members) for trait in self._about}
        self._models = replace(state, squares=tuple(squares.get(trait, given) for trait, given in zip(self._names[:, 0].tolist(), state.squares, strict=True)))

    def predictors(self, trait: int) -> np.ndarray:
        """The log odds of everybody in each chain of a yes/no ``trait`` as it stands [chains, n], with the covariates' best part."""
        return self._about[trait].predictors(self._models.residuals[self._names[:, 0] == trait])

    @property
    def references(self) -> Mapping[int, Reference]:
        """What the likelihood of each yes/no trait is written about now."""
        return self._about

    @property
    def follows(self) -> np.ndarray:
        """How much of what the second chain passes on the first one has [chains, chains] (``relate``)."""
        return self._follows

    @property
    def names(self) -> np.ndarray:
        """Each chain's trait and its number there [chains, 2]."""
        return self._names

    def pulls(self, chains: np.ndarray) -> np.ndarray:
        """The slopes of ``chains``' log likelihoods in each person's log odds, as their references have it [chains, n]."""
        return self._models.masks[chains] * self._models.residuals[chains]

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

    def relate(self, follows: np.ndarray, share: np.ndarray, left: np.ndarray) -> None:
        """From now on a chain has what others pass on: ``follows`` [chains, chains] says how much of the second one's the first one has, and an effect that is new in a chain and acts is passed on with the
        probability ``share`` [chains], more than 0 for all of them. It acts with ``left`` [chains] times its law's chance. ``effect`` is then what is new, ``passed`` [chains, members] where it is passed on, and ``handed`` [people, chains] the score of that. What
        a chain has goes with ``follows`` at once, and so do the residuals."""
        if not self.passed.shape[0]:
            self.passed, self.handed = np.zeros(self.effect.shape, dtype=np.bool_), np.zeros(self._image.shape, dtype=np.float32)
        change, state = follows - self._follows, self._models
        for chain in np.flatnonzero(change.any(axis=1)):
            by, own = np.flatnonzero(change[chain]), state.columns[chain]
            image, covariates, weights, root = self.handed[:, by] @ change[chain, by], self._covariates[:, own], self._weights[:, chain], state.masks[chain]
            factor = self._factors[chain, : own.size, : own.size]
            state.residuals[chain] -= root * (image - covariates @ (factor @ (factor.T @ (covariates.T @ (weights * image)))))
        self._kin, self._follows = Kin.of(follows, share, left), follows.copy()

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
        visits = np.empty((self.sums.shape[0], 1, self.sums.shape[2]))
        visits[:, 0, self._pieces.members] = np.repeat(self.visits, np.diff(self._pieces.bounds), axis=1)
        with np.errstate(invalid="ignore"):
            return self.sums / visits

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
        return self._source.together(one_read, (self, noise))

    def held(self) -> dict[str, Any]:
        """All that chains of the same names, seed and laws need to ``go_on`` elsewhere to the bit, as it stands until the next read. What the records say about a yes/no trait's
        ``Reference`` they say there again."""
        found = {name: getattr(self, name) for name in _HELD if name in vars(self)}
        if self._about:
            found["about"] = {trait: tuple(reference) for trait, reference in self._about.items()}
        return {"residuals": self.residuals(), "reads": np.array(self.reads), **found}

    def go_on(self, residuals: np.ndarray, reads: int, about: Mapping[int, tuple[np.ndarray, ...]] | None = None, **held: np.ndarray) -> None:
        for trait, reference in (about or {}).items():
            self.write_about(trait, Reference(*reference))
        self._models.residuals[:], self.reads = residuals, int(reads)
        self.restart()
        for name, values in held.items():
            getattr(self, name)[:] = values

    def _weigh_anew(self) -> None:
        """Every trait goes by the weights that its people have now. What it went by before is given back first, unless another still does, here or in other chains on the source."""
        in_use = self._source.kept().setdefault((_Weighed, self._pieces.key), weakref.WeakSet())
        weights = [np.square(mask) for mask in self._models.masks[self._first]]
        changed = [trait for trait, (own, now) in enumerate(zip(self._by_trait, weights)) if own is None or not np.array_equal(own.weights, now)]
        for trait in changed:
            self._by_trait[trait] = None
        self._weighed = []
        for trait in changed:
            adjusted, there = self._adjusted[trait], [own for own in in_use if np.array_equal(own.weights, weights[trait])]
            # The same covariates are one array for everybody (``shared_covariates``), whoever has the trait.
            found = next((own for own in there if own.everybody is adjusted.everybody), None)
            if found is None:
                shares = shares_of(weights[trait])
                tables = there[0].tables if there else self._tables if shares is None else _Tables(self._pieces, shares)
                found = _Weighed(tables, weights[trait], adjusted, self.effect.shape[1])
                in_use.add(found)
            self._by_trait[trait] = found
        self._weighed = list(dict.fromkeys(self._by_trait))
        self._covered = np.array([self._weighed.index(own) for own in self._by_trait], dtype=np.int64)
        self._lanes = np.array([own.lanes for own in self._weighed], dtype=np.int64)
        tables = list(dict.fromkeys(own.tables for own in self._weighed))
        self._among = np.array([tables.index(own.tables) for own in self._weighed], dtype=np.int64)

    def begin(self, noise: np.ndarray, pieces: Sequence[int] | None = None, gather: Callable[[int, np.ndarray, np.ndarray], None] | None = None) -> None:
        """A read begins, each chain at its ``noise``, 1 for a yes/no trait. Only ``pieces`` move, or all; the effects of the others stay in the residuals.

        ``gather`` takes what the sums and the visits else would count, after each piece: its number, its members and their part of the sums, over this read alone."""
        self._gather = gather
        if np.any(np.asarray(noise)[np.isin(self._names[:, 0], list(self._about))] != 1.0):
            raise ValueError("a yes/no trait's noise is in its weights")
        self._weigh_anew()
        self._open(noise, pieces)
        self._carried = self._carried.astype(np.float32)
        self._laid = laid(list(self.laws.values()), self._numbers)

    def end(self) -> np.ndarray:
        """After the last block: the residuals [chains, n]."""
        self._close()
        self.reads += 1
        gathered, self._gather = self._gather is not None, None
        if not gathered:
            self.visits[:, list(self._moving)] += self._passes * np.bincount(self._sets)[:, None]
        return self.residuals()

    def _genotypes(self, number: int, codes: SharedRows, rows: np.ndarray) -> _Genotypes:
        return self._weighed[0].tables.of(number, codes, rows)

    def _sweep_piece(self, number: int, here: slice, genotypes: _Genotypes) -> None:
        products = genotypes.codes.back(self._carried, self._sums, np.float32)
        steps, handed = self._drawn(number, here, genotypes, products)
        self._move_by(genotypes, here, np.arange(self.model_count), steps)
        if handed.any():
            genotypes.codes.accumulate(row_sums(genotypes.record, self._signs[here], np.ascontiguousarray(handed.T), genotypes.codes.place.shape[0]), self.handed)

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

    def _drawn(self, number: int, here: slice, genotypes: _Genotypes, products: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Every chain's passes over a piece: its members' steps, and those of what it passes on [chains, members]."""
        tables, loads = dict[int, np.ndarray](), np.zeros((len(self._weighed), here.stop - here.start, int(self._lanes.max())), dtype=np.float32)
        for own, among, load in zip(self._weighed, self._among.tolist(), loads):
            tables[among] = own.at(number, here, genotypes)
            load[:, : own.lanes] = own.load[here]
        linked, _ends, partners = zip(*(own.links[number] for own in self._weighed))
        for trait, told in self._told.items():
            if number not in told:
                self._tell(trait, number, here, genotypes)
        state, laws, members = self._models, self.laws.values(), self._pieces.members[here]
        likelihoods = all_measured(len(self.laws), members.size)
        if self._own:
            rows = {trait: row for row, trait in enumerate(self._own)}
            likelihoods = _Own(np.array([rows.get(trait, -1) for trait in self.laws], dtype=np.int64), np.stack([values[:, here] for values in self._own.values()]))
        laws_here = _Laws(
            *self._laid, np.stack([state.classes[one][here] for one in self._first]), np.stack([law.log_scale[members] for law in laws]),
            np.stack([np.ones(members.size) if law.acting is None else law.acting[members] for law in laws]),
        )
        effect, squares = self.effect.take(members, axis=1), np.stack([values[here] for values in state.squares])
        steps, found = effect.astype(np.float64), np.empty((self.model_count, len(SUMS) + self._numbers, members.size))
        passed, handed = self.passed.take(members, axis=1) if self.passed.shape[0] else np.zeros(effect.shape, dtype=np.bool_), np.zeros(effect.shape)
        keys = np.array([np.random.SeedSequence([self._seed, trait, chain, self.reads, number]).generate_state(1)[0] for trait, chain in self._names.tolist()], dtype=np.int64)
        launch(
            _draw, products, genotypes.record, self._signs[here], tables[0][None] if len(tables) == 1 else np.stack([tables[among] for among in range(len(tables))]), self._among, loads, self._lanes,
            np.stack([own.left[here] for own in self._weighed]), np.concatenate(linked), np.cumsum([0, *map(len, linked)]), np.concatenate(partners), laws_here, likelihoods, self._owner, self._covered, self.sizes, squares, self._noise, self._before, self._passes, keys, effect, steps, found,
            self._kin, passed, handed,
        )
        self.effect[:, members] = effect
        if self.passed.shape[0]:
            self.passed[:, members] = passed
        if self._gather is None:
            for one, into in zip(found, self._sets):
                self.sums[into][:, members] += one
        else:
            of_sets = np.zeros((self.visits.shape[0], *found.shape[1:]))
            for one, into in zip(found, self._sets):
                of_sets[into] += one
            self._gather(number, members, of_sets)
        return steps, handed
