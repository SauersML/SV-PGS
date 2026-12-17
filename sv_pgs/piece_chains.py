"""Samples from the posterior of the effects, by Gibbs sweeps over the pieces of ``piece_sweeps``.

A chain is a model of a ``Part``: it has its trait's law and its own noise, weights and overall size of the effects. At a piece one product with its genotypes
gives every chain its records' x_j'r. Then each chain goes through the piece's members several times and draws each effect from its law given all others, its node summed
over; the steps come off by the piece's table of correlations, less what the covariates explain of them (``_loads``): two records that follow the same ancestry aren't linked
beside it. One product moves all residuals. So the residual is that of the effects as they are held, and what the table
rounds away is gone at the piece's next product. These products are most of a read, and in single precision: what that rounds in x_j'r is far below the spread that the
people's noise gives it.

After every pass linked members may trade places: the effects of two records, with their nodes, or their negatives where the correlation is negative. Without that a chain
leaves an effect at the record that found it first. Which pair is proposed depends on the correlations beside the covariates alone, and a trade undoes itself, so it
is taken by the ratio of the posterior's densities."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import fields
from functools import cached_property
from typing import Any, NamedTuple

import numba
import numpy as np

from sv_pgs.compiled import compiled
from sv_pgs.dual_solve import BlockWork
from sv_pgs.host_kernels import launch
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.piece_sweeps import _BY_MODEL, _MEAN, _UNIT, PIECE, Part, PieceSweeps, _add_row, _Genotypes, _largest, _nodes
from sv_pgs.shared_covariates import Adjusted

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

_LOWEST = np.float32(np.ceil(np.log(np.finfo(np.float32).tiny)))
"""Below this an exponential counts as this one's, for beside a law's largest weight, near 1, it is nothing."""

_ROUNDS = np.float32(1.5 * 2.0**23)
"""Added to a small number it leaves the nearest whole one in the lowest bits."""

_PER_LN2, _LN2_HIGH, _LN2_LOW = np.float32(1.0 / np.log(2.0)), np.float32(0.693359375), np.float32(np.log(2.0) - 0.693359375)
"""log 2 in two parts: the first has 9 bits, so its product with an exponent is exact."""

_SERIES = tuple(np.float32(1.0 / factorial) for factorial in (2, 6, 24, 120, 720, 5040))
"""The terms of the exponential series from x^2 to x^7: the next is below the last digit where |x| is at most log 2 / 2."""


@compiled(nogil=True, fastmath={"contract"})
def _exponentials(values, powers):
    """values = e^values for values of at most 0, in single precision, as ``piece_sweeps._exponentials`` in double."""
    second, third, fourth, fifth, sixth, seventh = _SERIES
    one, bias = np.float32(1.0), np.int32(127)
    bits = powers.view(np.int32)
    for i in range(values.shape[0]):
        value = _LOWEST if values[i] < _LOWEST else values[i]
        powers[i] = value * _PER_LN2 + _ROUNDS
        whole = powers[i] - _ROUNDS
        x = (value - whole * _LN2_HIGH) - whole * _LN2_LOW
        values[i] = one + x * (one + x * (second + x * (third + x * (fourth + x * (fifth + x * (sixth + x * seventh))))))
    for i in range(values.shape[0]):
        bits[i] = np.int32((bits[i] + bias) << 23)
    for i in range(values.shape[0]):
        values[i] *= powers[i]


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


@compiled(parallel=True, nogil=True, error_model="numpy")
def _draw(products, record, signs, table, loads, lanes, left, linked, ends, partners, laws, owner, covered, sizes, squares, noise, before, passes, keys, effect, steps, found):
    """``before`` and ``passes`` Gibbs passes of every chain over a piece, trades after each, under the law of the chain's ``owner`` with its ``sizes`` added to all log
    variances: ``effect`` [chains, members] in place, the ``steps`` from what stands there, and in ``found`` [chains, ``SUMS`` and then the law's numbers, members]
    the sums of the ``passes``. ``loads`` with their ``lanes``, what is ``left`` (``_loads``) and who may trade (``links``) are by set of covariates, and ``covered`` [traits] says which is a trait's."""
    numbers = laws.rates.shape[1]
    summed = found.shape[1] - numbers
    for one in numba.prange(effect.shape[0]):
        k = np.int64(one)
        np.random.seed(keys[k])
        t, s, members = owner[k], noise[k], record.shape[0]
        count = laws.counts[t]
        mine, node, sums, nodes = effect[k], np.zeros(members, dtype=np.int32), found[k], -(-count // _LANES) * _LANES
        terms, weights, powers = np.empty((members, _KINDS, nodes), dtype=np.float32), np.empty(nodes, dtype=np.float32), np.empty(nodes, dtype=np.float32)
        load, root, least = loads[covered[t]], signs * np.sqrt(squares[k] / left[covered[t]]), np.empty(members)
        moved, way, seen = np.zeros(members, dtype=np.float32), np.zeros(lanes[covered[t]], dtype=np.float32), np.zeros((members if numbers else 0, 2, nodes), dtype=np.float32)
        classes, log_density, grid, acts, log_scale = laws.classes[t], laws.log_density[t], laws.grid[t], laws.acts[t], laws.log_scale[t] + sizes[k]
        acting, resting = np.log(laws.acting[t]), np.log1p(-laws.acting[t])
        able, among = linked[ends[covered[t]] : ends[covered[t] + 1]], partners[covered[t]]
        _lay_out(squares[k], log_scale, classes, log_density, grid, acts, acting, resting, count, s, terms, least)
        sums[:] = 0.0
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
                products, k, record, signs, table, load, able, among, classes, squares[k], log_scale, log_density, grid, acts, acting, resting, s, root, mine, node, moved,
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


def _loads(genotypes: _Genotypes, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How much of each member's standard deviation goes along each of the covariates' ``directions`` [n, k] over everybody (``Adjusted.directions``); and the share of
    its variance that they leave. Two members' correlation beside the covariates is what the table has, less the product of their loads, over the roots of those shares. Like
    the table this is of all people alike, and so the same for every trait with these covariates, also for one that only people of one ancestry have."""
    codes, everybody = genotypes.codes, np.ones((directions.shape[0], 1))
    spread = (codes.back_squared(everybody) - np.square(codes.back(everybody)) / everybody.size)[:, 0]
    varies = spread > everybody.size * np.finfo(np.float64).eps
    loads = codes.back(directions) * np.where(varies, 1.0 / np.sqrt(np.where(varies, spread, 1.0)), 0.0)[:, None]
    # A member that the covariates explain altogether has squares of about 0, and so no pull on the others, whatever is left of it here.
    left = np.maximum(1.0 - np.square(loads).sum(axis=1), _UNIT)
    return loads[genotypes.record].astype(np.float32), left[genotypes.record]


def chains_of(part: Part, count: int) -> Part:
    """``count`` chains of each of ``part``'s models, one model's after the other's. What has an entry for each model is shared, for chains only read it."""
    models = np.repeat(np.arange(len(part.pieces)), count)
    return Part(**{
        own.name: tuple(getattr(part, own.name)[model] for model in models) if own.name in _BY_MODEL else getattr(part, own.name)[models] for own in fields(Part)
    })


def chain_bytes(members: int, samples: int, nodes: int) -> int:
    """The host's bytes of one chain, beside its ``Part`` and its set's sums: its effects, its people's weights, image and residuals, its terms at a piece and what it has seen of
    the nodes there."""
    of_piece = PIECE * (_KINDS + 2) * (nodes + _LANES) * np.dtype(np.float32).itemsize
    return np.dtype(np.float32).itemsize * members + len(("weights", "image", "carried")) * np.dtype(np.float32).itemsize * samples + of_piece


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


class PieceChains(PieceSweeps):
    """The models of ``parts`` as chains, each from the means its ``Part`` holds: ``begin``, ``step`` and ``end`` as for sweeps, at ``end`` the residuals alone.

    ``names`` [chains, 2]: each one's trait and its number among the trait's chains. With the ``seed`` they alone decide its random numbers, so a trait's chains are the same to
    the bit whatever stands beside them. ``adjusted``: each trait's covariates, the traits in rising order. All that is told of members is in the fit's own order, whichever pieces they are in. ``sets``: the set of sums that each adds to. At a visit a chain goes ``before`` times through a piece's members and then ``passes`` times
    more, which count. ``laws`` [trait]: at first the ``Part``'s, with an entry for the slope in each of ``numbers`` once a law has rates; they may be others at every read."""

    def __init__(
        self, source: Any, group: np.ndarray, sign: np.ndarray, adjusted: Sequence[Adjusted], parts: Sequence[Part], *, names: np.ndarray, sets: Sequence[int], passes: int, seed: int,
        before: int = 0, numbers: int = 0,
    ) -> None:
        super().__init__(source, group, sign, adjusted[0].values, parts)
        self._source = source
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
        self._links: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._weights, self._image = self._weights.astype(np.float32), self._image.astype(np.float32)
        # The same covariates are one array there (``shared_covariates``), whoever has the trait.
        everybody = [id(own.everybody) for own in adjusted]
        different = list(dict.fromkeys(everybody))
        self._covered = np.array([different.index(own) for own in everybody], dtype=np.int64)
        self._directions = [adjusted[everybody.index(own)].directions for own in different]
        shape = len(different), self.effect.shape[1]
        self._lanes, broker = np.array([-(-own.shape[1] // _LANES) * _LANES for own in self._directions], dtype=np.int64), current_broker()
        lanes = int(self._lanes.max())
        if broker is not None:
            broker.reserve(HOST, shape[0] * explained_bytes(shape[1], lanes), "what covariates explain of each record, and its partners beside them").release_with(self)
        self._load, self._left = np.zeros((*shape, lanes), dtype=np.float32), np.empty(shape)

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

    def held(self) -> dict[str, np.ndarray]:
        """All that chains of the same names, seed and laws need to ``go_on`` elsewhere to the bit."""
        return {"residuals": self.residuals(), "reads": np.array(self.reads), **{name: getattr(self, name).copy() for name in _HELD}}

    def go_on(self, residuals: np.ndarray, reads: int, **held: np.ndarray) -> None:
        self._models.residuals[:], self.reads = residuals, int(reads)
        for name in _HELD:
            getattr(self, name)[:] = held[name]

    def begin(self, noise: np.ndarray, pieces: Sequence[int] | None = None, gather: Callable[[int, np.ndarray, np.ndarray], None] | None = None) -> None:
        """A read begins, each chain at its ``noise``. Only ``pieces`` move, or all; the effects of the others stay in the residuals.

        ``gather`` takes what the sums and the visits else would count, after each piece: its number, its members and their part of the sums, over this read alone."""
        self._open(noise, pieces)
        self._gather = gather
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

    def _sweep_piece(self, number: int, here: slice, genotypes: _Genotypes) -> None:
        products = genotypes.codes.back(self._carried, self._sums, np.float32)
        self._move_by(genotypes, here, np.arange(self.model_count), self._drawn(number, here, genotypes, products))

    def _drawn(self, number: int, here: slice, genotypes: _Genotypes, products: np.ndarray) -> np.ndarray:
        """Every chain's passes over a piece: its members' steps [chains, members]."""
        if number not in self._links:
            tables = list[np.ndarray]()
            for load, left, directions in zip(self._load, self._left, self._directions):
                along, left[here] = _loads(genotypes, directions)
                load[here, : directions.shape[1]] = along
                tables.append(_beside(genotypes.table, along, left[here]))
            self._links[number] = links(tables)
        state, laws, members = self._models, self.laws.values(), self._pieces.members[here]
        own = _Laws(
            *self._laid, np.stack([state.classes[one][here] for one in self._first]), np.stack([law.log_scale[members] for law in laws]),
            np.stack([np.ones(members.size) if law.acting is None else law.acting[members] for law in laws]),
        )
        effect, squares = self.effect.take(members, axis=1), np.stack([values[here] for values in state.squares])
        steps, found = effect.astype(np.float64), np.empty((self.model_count, len(SUMS) + self._numbers, members.size))
        keys = np.array([np.random.SeedSequence([self._seed, trait, chain, self.reads, number]).generate_state(1)[0] for trait, chain in self._names.tolist()], dtype=np.int64)
        launch(
            _draw, products, genotypes.record, self._signs[here], genotypes.table, np.ascontiguousarray(self._load[:, here]), self._lanes, np.ascontiguousarray(self._left[:, here]),
            *self._links[number], own, self._owner, self._covered, self.sizes, squares, self._noise, self._before, self._passes, keys, effect, steps, found,
        )
        self.effect[:, members] = effect
        if self._gather is None:
            for one, into in zip(found, self._sets):
                self.sums[into][:, members] += one
        else:
            of_sets = np.zeros((self.visits.shape[0], *found.shape[1:]))
            for one, into in zip(found, self._sets):
                of_sets[into] += one
            self._gather(number, members, of_sets)
        return steps
