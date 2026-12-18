"""A piece's records drawn anew in every chain of yes/no traits: the compiled loops of ``yes_no_chains``.

A member's effect is drawn as a measured trait's is (``visits``), but from the likelihood that its record has by itself (``yes_no_terms``), at a noise of 1. Linked members trade places by the same rule."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import nullcontext
from typing import NamedTuple

import numba
import numpy as np

from sv_pgs.compiled import compiled
from sv_pgs.exponentials import WIDEST, exponential, growth, logarithm, normal
from sv_pgs.host_kernels import all_workers, launch
from sv_pgs.lanes import LANES, STATE, along, at_most, begin, every, larger, largest, last, reached, read, smaller, square_root, total, uniform, where, write
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.piece_sweeps import _UNIT
from sv_pgs.visits import SUMS, _LEAST, _partner, _partner_count
from sv_pgs.yes_no_terms import BEYOND, CURVE, NARROW, Terms, _end, _gain, _lost_over, _peak, _points, _scale, _wide_masses, in_units

OWN_TERMS = tuple(name for name in Terms._fields if name != "square")
"""What a yes/no trait's member has beside its square."""

_UNITS = ("an effect of 1", "a product of 1 with the residual", "the likelihood's peak")
"""What is told in a yes/no trait's member's own units: how large each is there."""

_OF_LAW = ("log weight", "variance", "log density at no effect")
"""What a yes/no trait's member keeps of each node, the last but for a factor that all of them have."""

_NOTHING = np.float32(np.log(np.finfo(np.float32).eps))
"""The log of a share that rounding in single precision hides."""


class Likelihoods(NamedTuple):
    """What the visits to a yes/no trait's records need and all its chains share, for the members of one piece. All is as for a chain with the ``largest`` [traits]
    of their overall sizes. In units that are smaller by the root of what another chain's size is less, the same law and the same points are its own.

    ``curve`` [traits, ``CURVE``, members], and in ``units`` [traits, ``_UNITS``, members] how many units an effect of 1 is, how many a product of 1 with the residual moves it, and where the likelihood has its peak. ``law`` [traits,
    members, ``_OF_LAW``, nodes] is what it says of the nodes, and in ``close`` are the first two of the narrow ones, in single precision and filled up to whole lanes. The others are summed over points, and ``whole`` [traits,
    members] is the log of all their mass. The ``line`` has each trait's points, one trait's after the other's, with no effect in the ``middle`` [traits]. A member has as many of them to each side as it needs, in whole blocks of
    lanes: from ``starts`` [traits, members + 1] on, up to the next member's, are its ``mass`` at these and its ``slopes`` [numbers, points of all members]."""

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


def _own_of(largest: np.ndarray, curve: np.ndarray, units: np.ndarray, nodes: int) -> Likelihoods:
    """``Likelihoods`` without points yet, its laws of so many ``nodes`` still to be filled in."""
    traits, members, single = largest.shape[0], curve.shape[2], np.float32
    return Likelihoods(
        largest, curve, units, np.empty((traits, members, len(_OF_LAW), nodes)), np.empty((traits, members, 2, -(-nodes // LANES) * LANES), dtype=single), np.empty((traits, members), dtype=single),
        np.empty(0, dtype=single), np.empty(traits, dtype=np.int64), np.zeros((traits, members + 1), dtype=np.int64), np.empty(0, dtype=single), np.empty((0, 0), dtype=single),
    )


@compiled(parallel=True, nogil=True, error_model="numpy")
def _own_units(terms, squares, curve, units):
    """``curve`` and ``units`` (``Likelihoods``) of members with the ``terms`` [traits, ``OWN_TERMS``, members] and ``squares`` [traits, members]."""
    members = terms.shape[2]
    for one in numba.prange(terms.shape[0] * members):
        t, j = np.int64(one) // members, np.int64(one) % members
        in_units(terms[t, :, j : j + 1], curve[t, :, j : j + 1])
        size = np.sqrt(max(squares[t, j], _LEAST) / curve[t, 3, j])
        units[t, 0, j], units[t, 1, j] = size, size / squares[t, j] if squares[t, j] > 0.0 else 0.0
        units[t, 2, j] = _peak(curve[t, 0, j], curve[t, 1, j], curve[t, 2, j], curve[t, 3, j])


@compiled(parallel=True, nogil=True, error_model="numpy")
def _own_reach(products, record, signs, owner, less, squares, effect, curve, units, gains, reach):
    """For each chain of a yes/no trait: how much each member's likelihood can win [chains, members], and how far from no effect any has its peak, beside what the others are now or without them."""
    for one in numba.prange(owner.shape[0]):
        k = np.int64(one)
        t, far = owner[k], 0.0
        for j in range(record.shape[0]):
            gains[k, j] = 0.0
            if squares[t, j] > 0.0:
                pull, bend, share, square = curve[t, :, j]
                size, per, peak = units[t, :, j]
                shift = pull / square - signs[j] * products[record[j], k] * per - np.float64(effect[k, j]) * size
                for start in (0.0, shift):
                    gains[k, j], far = max(gains[k, j], _gain(start, peak, pull, bend, share, square)), max(far, abs(peak - start))
        reach[k] = (far + BEYOND) / less[k]


@compiled(parallel=True, nogil=True, error_model="numpy")
def _own_laws(laws, largest, units, gains, own_law, own_close, own_whole, ends):
    """``law``, ``close`` and ``whole`` of ``Likelihoods``, and how far out each member's effects can be [traits, members]. Numba leaves out what is written to an array it finds in a tuple, so
    each has its own name here."""
    members = ends.shape[1]
    for one in numba.prange(ends.shape[0] * members):
        t, j = np.int64(one) // members, np.int64(one) % members
        of, size, widest, whole = laws.classes[t, j], units[t, 0, j], 0.0, 0.0
        resting, acting, scale = laws.chances[t, 0, j], laws.chances[t, 1, j], laws.log_scale[t, j] + largest[t] + 2.0 * np.log(size)
        law, close = own_law[t, j], own_close[t, j]
        close[0], close[1] = -np.inf, 0.0
        for m in range(laws.counts[t]):
            law[0, m] = _worth(laws.log_density[t, of], laws.acts[t], acting, resting, m)
            law[1, m] = np.exp(laws.log_scale[t, j] + largest[t] + laws.grid[t, of, m]) * size * size
            law[2, m] = law[0, m] - 0.5 * (scale + laws.grid[t, of, m])
            if law[1, m] <= NARROW:
                close[0, m], close[1, m] = law[0, m], law[1, m]
            else:
                widest, whole = max(widest, law[1, m]), whole + np.exp(law[0, m])
        own_whole[t, j], ends[t, j] = np.log(whole), _end(gains[t, j], widest)


@compiled(parallel=True, nogil=True, error_model="numpy")
def _own_masses(laws, own, lot, halves, far, apart, mass, slopes):
    """``mass`` and ``slopes`` of ``own`` for the traits of a ``lot``, each under its own name, as in ``_own_laws``. A member has mass at its first points on either side of no effect, ``halves`` [traits, members] many. The
    traits' points are so ``far`` out and so far ``apart``, in double precision and laid out as the ``line``."""
    members = halves.shape[1]
    for one in numba.prange(lot.shape[0] * members):
        t, j = lot[np.int64(one) // members], np.int64(one) % members
        start, end, from_here = own.starts[t, j], own.starts[t, j + 1], own.middle[t]
        mass[start:end] = -np.inf
        if end > start:
            half, middle, count = halves[t, j], (start + end) // 2, laws.counts[t]
            here = slice(middle - half, middle + half + 1)
            _wide_masses(
                far[from_here:], apart[from_here:], half, own.law[t, j, 0, :count], own.law[t, j, 1, :count], laws.rates[t], laws.stretches[t], mass[here], slopes[:, here],
            )


def _tasks(chains: np.ndarray, owner: np.ndarray) -> np.ndarray:
    """These ``chains`` as the processors take them [tasks, 8], the rest of a task -1: eight at once that have the same ``owner``. Which go together is the same whatever other traits there are, and so
    are a chain's draws."""
    own = [chains[owner[chains] == trait] for trait in np.unique(owner[chains])]
    tasks, first = np.full((sum(-(-its.size // LANES) for its in own), LANES), -1, dtype=np.int64), 0
    for its in own:
        tasks[first:].reshape(-1)[: its.size] = its
        first += -(-its.size // LANES)
    return tasks


def shared_by_chains(terms, squares, laws, owner, sizes, products, record, signs, effect) -> Iterator[tuple[np.ndarray, Likelihoods]]:
    """All chains in lots, the ``_tasks`` of each lot with the ``Likelihoods`` they need, before any of them moves. ``terms`` [traits, ``OWN_TERMS``, members] are in the order of the
    ``laws``. A member has the more points the further a chain stands from where its likelihood has the peak. So a lot has as many of the traits as there is memory for, at least one, whose points are its own: which
    ones move together changes no draw. A lot's arrays have to be let go before the next is asked for."""
    (traits, _terms, members), numbers, broker = terms.shape, laws.rates.shape[1], current_broker()
    largest = np.full(traits, -np.inf)
    np.maximum.at(largest, owner, sizes)
    less = np.exp(0.5 * (sizes - largest[owner]))
    curve, units, square = np.empty((traits, len(CURVE), members)), np.empty((traits, len(_UNITS), members)), np.stack([squares[np.argmax(owner == trait)] for trait in range(traits)])
    launch(_own_units, terms, square, curve, units)
    gains, reach, ends = np.empty((owner.size, members)), np.empty(owner.size), np.empty((traits, members))
    launch(_own_reach, products, record, signs, owner, less, square, effect, curve, units, gains, reach)
    own = _own_of(largest, curve, units, int(laws.counts.max()))
    launch(_own_laws, laws, largest, units, np.stack([gains[owner == trait].max(axis=0) for trait in range(traits)]), own.law, own.close, own.whole, ends)
    points = [_points(float(reach[owner == trait].max()), float(ends[trait].max())) for trait in range(traits)]
    halves = np.stack([np.minimum(np.searchsorted(far, out), far.size - 1) for (far, _apart), out in zip(points, ends)])
    middles = np.array([-(-far.size // LANES) * LANES for far, _apart in points])
    outwards = [np.pad(far, (0, middle - far.size), mode="edge") for (far, _apart), middle in zip(points, middles)]
    line = np.concatenate([way for far in outwards for way in (-far[-1:], -far[:0:-1], far)])
    apart = np.concatenate([np.pad(way, (middle, middle - way.size)) for (_far, way), middle in zip(points, middles)])
    counts = np.where(own.whole > -np.inf, 2 * LANES * (halves // LANES + 1), 0)
    of_trait, longest, tasks = counts.sum(axis=1), counts.max(axis=1), -(-np.bincount(owner, minlength=traits) // LANES)
    own = own._replace(line=line.astype(np.float32), middle=2 * np.cumsum(middles) - middles)
    # A processor holds, for one member at a time, what ``_weigh_own`` fills for eight chains.
    standing, single, first = sum(part.nbytes for part in own) + gains.nbytes + line.nbytes + apart.nbytes, np.dtype(np.float32).itemsize, 0
    while first < traits:
        together, on_processor = np.cumsum(of_trait[first:]), LANES * np.maximum.accumulate(longest[first:])
        needed = standing + single * ((1 + numbers) * together + np.minimum(np.cumsum(tasks[first:]), all_workers()) * on_processor)
        count = traits - first if broker is None else max(int(np.searchsorted(needed, broker.reclaimable(HOST), side="right")), 1)
        lot, total = np.arange(first, first + count), int(together[count - 1])
        starts = np.zeros((traits, members + 1), dtype=np.int64)
        starts[lot, 1:] = np.cumsum(counts[lot]).reshape(count, members)
        starts[lot, 0] = together[:count] - of_trait[lot]
        reason = f"the points at which a piece's effects on yes/no traits are weighed, up to {int(longest[lot].max())} a record"
        with nullcontext() if broker is None else broker.reserve(HOST, int(needed[count - 1]), reason):
            filled = own._replace(starts=starts, mass=np.empty(total, dtype=np.float32), slopes=np.zeros((numbers, total), dtype=np.float32))
            launch(_own_masses, laws, filled, lot, halves, line, apart, filled.mass, filled.slopes)
            yield _tasks(np.flatnonzero((owner >= first) & (owner < first + count)), owner), filled
            del filled
        first += count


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


_OF_MEMBER = ("pull", "bend", "share", "scale", "square over bend", "square", "no effect", "an effect of 1", "a product of 1 with the residual", "the likelihood's peak")
"""What a visit takes of a yes/no trait's member, in the units of a chain of its largest size: its curve, its curve's ``_scale``, and in ``no effect`` where the parabola about the reference has its peak."""


def own_numbers(nodes: int, numbers: int) -> int:
    """The numbers in single precision that a processor holds of each member while it draws eight chains of a yes/no trait (``_own_passes``), whose law has so many ``nodes`` and is made of ``numbers``."""
    return len(_OF_MEMBER) + len(_OF_LAW) * nodes + LANES * (len(("product", "effect", "node", "moved")) + len(SUMS) + numbers)


@compiled(nogil=True, error_model="numpy")
def _told(curve, units, law):
    """``_OF_MEMBER`` and ``_OF_LAW`` of each member in single precision [members, ...], from a trait's ``Likelihoods``. In place of the law's variances stands 1 over them."""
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
def _own_passes(chains, products, record, signs, table, load, lanes, linked, partners, squares, own, t, sizes, rates, stretches, before, passes, root, keys, effect, steps, found):
    """The passes of eight chains of the trait ``t`` at once, as ``visits._passes`` are one measured chain's. Where it has fewer ``chains`` left, the places of -1 go along with the first and are let go.

    An effect lies under one of the narrow nodes, ``node``, or at a point of all wide ones together, -1. Every array has eight lanes beside each other for what it is told of, a member, a node or a point."""
    single = np.float32
    members, count, numbers = record.shape[0], rates.shape[1], rates.shape[0]
    nodes, summed = -(-count // LANES) * LANES, found.shape[1] - numbers
    units, close, starts, middle, longest = own.units[t], own.close[t][:, :, :nodes], own.starts[t], own.middle[t], 0
    of_member, law = _told(own.curve[t], units, own.law[t, :, :, :count])
    for j in range(members):
        longest = max(longest, starts[j + 1] - starts[j])
    own_products, held, node, moved = np.empty(members * LANES, dtype=single), np.empty(members * LANES, dtype=single), np.zeros(members * LANES, dtype=single), np.zeros(members * LANES, dtype=single)
    way, whole_row, state, each, key = np.zeros(lanes * LANES, dtype=single), np.empty(members, dtype=single), np.empty(STATE, dtype=np.uint32), np.empty(LANES, dtype=single), np.empty(LANES, dtype=np.int64)
    for lane in range(LANES):
        k = chains[lane] if chains[lane] >= 0 else chains[0]
        each[lane], key[lane] = np.exp(0.5 * (sizes[k] - own.largest[t])), keys[k]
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
            first, last, total, mean, steep = _weigh_own(line, own.mass[there], own.whole[t, j], close[j], here, less, shift, tight, centre, narrow, heights)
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


@compiled(parallel=True, nogil=True, error_model="numpy")
def draw(tasks, products, record, signs, tables, among, loads, lanes, left, linked, ends, partners, laws, own, owner, covered, sizes, squares, before, passes, keys, effect, steps, found):
    """``visits.draw`` for yes/no traits' chains, those of each of the ``tasks`` [tasks, 8] (``_tasks``) at once. ``own``: the likelihoods of their records."""
    for one in numba.prange(tasks.shape[0]):
        k = tasks[one, 0]
        t = owner[k]
        s, count = covered[t], laws.counts[t]
        _own_passes(
            tasks[one], products, record, signs, tables[among[s]], loads[s], lanes[s], linked[ends[s] : ends[s + 1]], partners[s], squares[k], own, t, sizes, laws.rates[t, :, :count],
            laws.stretches[t, :, :count], before, passes, signs * np.sqrt(squares[k] / left[s]), keys, effect, steps, found,
        )
