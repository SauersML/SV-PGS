"""One model for many traits of the same people: what sharing effects, learning a law from other traits and learning annotations give together, and each by itself.

    python -m benchmarks.run benchmarks.prior_study.one_model --settings "every records=1000 sweeps=1000" --seeds 0-29 --workers 16 --threads 1 --out FOLDER
    python -m benchmarks.prior_study.one_model FOLDER

A setting is one of ``SCENARIOS`` or ``every``, with ``records=`` (2,000 where it isn't said) and ``sweeps=`` (1,000). The second command prints the tables.

The traits stand in an order, the most informative first. Trait t's effect at record j, per standard deviation, is

    b_tj = sum_{e < t} a_te c_ej + new_tj,

where c_ej is what trait e passes on: all it has but those of its new effects that are private.

- **Effects.** A new effect is 0, or acts and is then normal with a log-normal variance, and is private or passed on. A record's chance to act and its variance follow the trait's law: the log odds of acting, the log of the variance that
  an average record is expected to have, the log width of the log-normal, and for each column of the records what it adds to the log odds and to the log variance. A part of the
  acting share is inherited, and only the rest is new; a part of the new effects is private.
- **Relations.** a_te is 0 or normal around a middle; how often it isn't 0, the middle and the spread are learned.
- **The law of laws.** Every number of a trait's law is normal around a middle with a spread that all traits have in common, or the trait is odd in it and has the wide prior of a trait by itself. A column's middle
  has a width around 0. Both that width and the spread can be next to nothing, so a column that doesn't matter ends at no effect in all traits.
- **Data.** The scores of all traits, with chance errors that go together because the people are the same.

All of it is drawn in one chain, each part given the others; nothing is approximate and nothing is switched on. The pieces by themselves are the same chain with less in it: a trait whose crowd is itself alone, no
columns, or no relations. ``told`` knows everything but the effects, so nothing can be better on average. The chains start twice, from few acting records without any relation and from many with all of them; ``apart``
says how far the two are from each other in r2.

r2 and slope are those of the score in the population that the correlations belong to, against the true genetic value; ``inside`` is for how many of 200 people the true value lies in the 90 % interval."""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import t as student

from sv_pgs.compiled import compiled
from sv_pgs.effect_law import MATTERS, PRIOR_SPREAD, WIDTHS, level_of

NODES = np.arange(-3.0, 3.1)
SHARES = np.exp(-0.5 * NODES**2) / np.exp(-0.5 * NODES**2).sum()
"""The log-normal, here of seven variances: the traits are drawn from the same, so it is exact."""
SHAPE = ("log odds of acting", "log expected variance", "log width")
ALONE_ODDS, ALONE = float(logit(0.01)), np.array([PRIOR_SPREAD[0], PRIOR_SPREAD[1], PRIOR_SPREAD[2]])
"""The wide prior's middle for the share that acts, on purpose not the truth, and the standard deviations of the three numbers of ``SHAPE``."""
INHERITED = np.arange(20) / 20.0
"""The parts of its acting share that a trait can inherit, none with a chance of one half."""
BLOCK, HERITABILITY, STRENGTHS = 20, 0.3, np.repeat([4.0, 1.0, 0.25, 0.06], 2)
"""Records that are linked, and each trait's people x heritability for each independent piece of the genome."""
DIFFER = (WIDTHS <= 1.0) & (np.arange(WIDTHS.size) > 0)
"""The spreads of a number of ``SHAPE`` over a crowd, in units of the wide prior's: its traits differ at most as much as that lets a single one."""
CARRIED = 3
"""How often a sweep tries to move each trait's law with its effects; a crowd's law of laws twice as often."""
KEPT, PEOPLE = 50, 200
LARGEST = 1.0 - 1e-12


@compiled(nogil=True)
def seeded(seed):
    np.random.seed(seed)


@compiled(nogil=True, error_model="numpy")
def height(numbers, columns, effect, part, slope, square, squares):
    """The log density of a trait's new effects [records] under its law, up to a constant. ``part``: how much of the acting share is new. ``slope`` [numbers] gets the slope and ``square`` the sum of the records'
    squared slopes, if ``squares``."""
    count, nodes, total = columns.shape[1], NODES.size, 0.0
    width, rest = np.exp(numbers[2]), 1.0 / (1.0 + np.exp(numbers[0]))
    first = numbers[1] + np.log1p(np.exp(-numbers[0])) - 0.5 * width * width
    own, log = np.empty(numbers.size), np.empty(nodes)
    slope[:] = 0.0
    if squares:
        square[:] = 0.0
    for j in range(columns.shape[0]):
        odds, place = numbers[0], first
        for k in range(count):
            odds += columns[j, k] * numbers[3 + k]
            place += columns[j, k] * numbers[3 + count + k]
        acting = min(1.0 / (1.0 + np.exp(-odds)), LARGEST)
        by_place = by_width = 0.0
        chance, held = part * acting, effect[j]
        if held == 0.0:
            total += np.log1p(-chance)
            by_odds = -chance * (1.0 - acting) / (1.0 - chance)
        else:
            by_odds = 1.0 - acting
            top, whole = -np.inf, 0.0
            for m in range(nodes):
                log[m] = np.log(SHARES[m]) - 0.5 * (place + width * NODES[m]) - 0.5 * held * held * np.exp(-place - width * NODES[m])
                top = max(top, log[m])
            if top == -np.inf:
                return -np.inf
            for m in range(nodes):
                whole += np.exp(log[m] - top)
            total += np.log(chance) + top + np.log(whole)
            for m in range(nodes):
                if log[m] == -np.inf:
                    continue
                steep = 0.5 * np.exp(log[m] - top) / whole * (held * held * np.exp(-place - width * NODES[m]) - 1.0)
                by_place += steep
                by_width += steep * (width * NODES[m] - width * width)
        own[0], own[1], own[2] = by_odds - by_place * rest, by_place, by_width
        for k in range(count):
            own[3 + k], own[3 + count + k] = by_odds * columns[j, k], by_place * columns[j, k]
        for a in range(own.size):
            slope[a] += own[a]
            if squares:
                for b in range(own.size):
                    square[a, b] += own[a] * own[b]
    return total


@compiled(nogil=True, error_model="numpy")
def swept(gram, said, across, chance, kinds, variance, factors, effect, field, expected):
    """One Gibbs sweep over all new effects [records, effects]: each trait's that are passed on, then its private ones, of which at most one acts at a record. ``said``: what the data say about each, ``across``
    [effects, effects] how much two at one record overlap, ``field`` the effects times ``gram`` [blocks, records, records]. ``chance`` [records, traits], split by ``kinds`` [traits, kinds], and ``variance``
    [records, traits] x ``factors`` [traits, nodes] are the laws. Adds each effect's mean given the others to ``expected``."""
    size, effects, traits, nodes = gram.shape[1], effect.shape[1], variance.shape[1], NODES.size
    many = kinds.shape[1]
    log, less, shrunk, slope = np.empty((many, nodes)), np.empty((many, nodes)), np.empty((many, nodes)), np.empty(many)
    for j in range(effect.shape[0]):
        first, at = j - j % size, j % size
        row = gram[j // size, at]
        for t in range(traits):
            was = t + traits if many == 2 and effect[j, t + traits] != 0.0 else t
            held, top = effect[j, was], 0.0
            for kind in range(many):
                u = t + kind * traits
                slope[kind] = said[j, u] + across[u, was] * row[at] * held
                for other in range(effects):
                    slope[kind] -= across[u, other] * field[j, other]
                for m in range(nodes):
                    own = variance[j, t] * factors[t, m]
                    less[kind, m] = 1.0 / (1.0 + own * across[u, u] * row[at])
                    shrunk[kind, m] = own * less[kind, m]
                    log[kind, m] = 0.5 * slope[kind] ** 2 * shrunk[kind, m]
                    top = max(top, log[kind, m])
            none = (1.0 - chance[j, t]) * np.exp(-top)
            whole = none
            for kind in range(many):
                for m in range(nodes):
                    log[kind, m] = chance[j, t] * kinds[t, kind] * SHARES[m] * np.exp(log[kind, m] - top) * np.sqrt(less[kind, m])
                    whole += log[kind, m]
            for kind in range(many):
                middle = 0.0
                for m in range(nodes):
                    middle += log[kind, m] * shrunk[kind, m]
                expected[j, t + kind * traits] += slope[kind] * middle / whole
            target, now, drawn = np.random.random() * whole - none, was, 0.0
            if target >= 0.0:
                for place in range(many * nodes):
                    kind, m = place // nodes, place % nodes
                    target -= log[kind, m]
                    if target < 0.0:
                        now, drawn = t + kind * traits, slope[kind] * shrunk[kind, m] + np.sqrt(shrunk[kind, m]) * np.random.standard_normal()
                        break
            if held != 0.0 or drawn != 0.0:
                effect[j, was] = 0.0
                effect[j, now] = drawn
                for i in range(size):
                    field[first + i, was] -= held * row[i]
                    field[first + i, now] += drawn * row[i]


@compiled(nogil=True, error_model="numpy")
def multiplied(gram, effect, field):
    """``field`` = ``gram`` x ``effect``."""
    size = gram.shape[1]
    field[:] = 0.0
    for j in range(effect.shape[0]):
        for u in range(effect.shape[1]):
            if effect[j, u] != 0.0:
                for i in range(size):
                    field[j - j % size + i, u] += gram[j // size, j % size, i] * effect[j, u]


@compiled(nogil=True, error_model="numpy")
def resized(gram, effect, field, said, across, numbers, middle, precision):
    """Every trait's new effects by a factor of their own, together with their expected variance: the law's density of them stays, so only the data and the variance's prior weigh it.

    ``field`` is made anew and not multiplied: what rounding left of effects that are gone would grow with the effects of a trait that was next to nothing, until the two no longer belong together."""
    effects, traits = effect.shape[1], numbers.shape[0]
    met, overlap, factor = np.zeros(effects), np.zeros((effects, effects)), np.ones(effects)
    for j in range(effect.shape[0]):
        for u in range(effects):
            if effect[j, u] != 0.0:
                met[u] += effect[j, u] * said[j, u]
                for other in range(effects):
                    overlap[u, other] += effect[j, u] * field[j, other] * across[u, other]
    for t in range(traits):
        for scatter in (0.05, 0.3, 1.0):
            step = scatter * np.random.standard_normal()
            gain = 0.5 * precision[t, 1] * ((numbers[t, 1] - middle[t, 1]) ** 2 - (numbers[t, 1] + 2.0 * step - middle[t, 1]) ** 2)
            there = factor.copy()
            for u in range(t, effects, traits):
                there[u] *= np.exp(step)
            for u in range(effects):
                gain += (there[u] - factor[u]) * met[u]
                for other in range(effects):
                    gain -= 0.5 * overlap[u, other] * (there[u] * there[other] - factor[u] * factor[other])
            if np.log(np.random.random()) < gain:
                factor[:] = there
                numbers[t, 1] += 2.0 * step
    effect *= factor
    multiplied(gram, effect, field)


@compiled(nogil=True, error_model="numpy")
def related(gram, score, reach, precision, weight, whole, effect, field, variance, factors, often, centre, square, together):
    """Draws every relation a_te, one after the other, with what comes from it; ``weight`` [traits, traits], ``whole`` = (1 - weight)^-1, the new effects and ``field`` in place. Gives how many aren't 0, their sum and
    the sum of their squares.

    ``together``: where trait t has a new effect, a_te c_e is taken off it, so that what t has there stays. Otherwise a relation between two traits that both found their effects by themselves could never begin:
    given what t has there is nothing left for it to explain. What t passes on stays too, unless the new effect is private: then t's followers get a_te c_e more. Both ways leave the posterior as it is."""
    records, traits, size = effect.shape[0], reach.size, gram.shape[1]
    shareable, left = np.zeros((records, traits)), np.empty((records, traits))
    for j in range(records):
        for t in range(traits):
            fitted = field[j, traits + t]
            for e in range(t + 1):
                shareable[j, t] += whole[t, e] * effect[j, e]
                fitted += whole[t, e] * field[j, e]
            left[j, t] = score[j, t] - reach[t] * fitted
    # A step of a_te moves the traits' effects by ``ways``[0] where t has nothing new, by ``ways``[1] where that is private, and by nothing where it is passed on.
    place, tight, new = np.empty(records, dtype=np.int64), np.empty(records), np.empty(records)
    along, image, pulled, its_image = np.empty((2, records)), np.empty((2, records)), np.empty((2, records)), np.empty((2, records))
    gone, log, ways, reading, met = np.empty(records), np.empty(NODES.size), np.empty((2, traits)), np.empty((2, traits)), np.empty((2, 2))
    count, total, squares = 0, 0.0, 0.0
    for t in range(1, traits):
        down = whole[:, t].copy()
        ways[0], ways[1] = down, down
        ways[1, t] = 0.0
        for way in range(2):
            for a in range(traits):
                reading[way, a] = 0.0
                for b in range(traits):
                    reading[way, a] += precision[a, b] * reach[b] * ways[way, b]
        for way in range(2):
            for other in range(2):
                met[way, other] = 0.0
                for a in range(traits):
                    met[way, other] += reach[a] * ways[way, a] * reading[other, a]
        for j in range(records):
            gone[j], tight[j], new[j], place[j] = 0.0, 0.0, 0.0, 0
            for way in range(2):
                pulled[way, j], its_image[way, j] = 0.0, 0.0
                for a in range(traits):
                    pulled[way, j] += reading[way, a] * left[j, a]
            if together and (effect[j, t] != 0.0 or effect[j, traits + t] != 0.0):
                place[j] = 2 if effect[j, t] != 0.0 else 1
                new[j] = effect[j, t] + effect[j, traits + t]
                # Under which of its nodes the effect lies, so that its density is normal.
                top, mass = -np.inf, 0.0
                for m in range(NODES.size):
                    own = variance[j, t] * factors[t, m]
                    log[m] = np.log(SHARES[m]) - 0.5 * np.log(own) - 0.5 * new[j] ** 2 / own
                    top = max(top, log[m])
                for m in range(NODES.size):
                    log[m] = np.exp(log[m] - top)
                    mass += log[m]
                target, chosen = np.random.random() * mass, NODES.size - 1
                for m in range(NODES.size):
                    target -= log[m]
                    if target < 0.0:
                        chosen = m
                        break
                tight[j] = 1.0 / (variance[j, t] * factors[t, chosen])
        for e in range(t):
            slope = curvature = 0.0
            for j in range(records):
                for way in range(2):
                    along[way, j] = shareable[j, e] if place[j] == way else 0.0
                    slope += along[way, j] * pulled[way, j]
                slope += tight[j] * new[j] * shareable[j, e]
                curvature += tight[j] * shareable[j, e] ** 2
            for way in range(2):
                for j in range(records):
                    block, first = j // size, j - j % size
                    image[way, j] = 0.0
                    for i in range(size):
                        image[way, j] += gram[block, j - first, i] * along[way, first + i]
            for j in range(records):
                for way in range(2):
                    for other in range(2):
                        curvature += met[way, other] * along[way, j] * image[other, j]
            now = weight[t, e]
            slope += curvature * now
            shrunk = square / (1.0 + square * curvature)
            value = (slope + centre / square) * shrunk
            odds = np.log(often / (1.0 - often)) + 0.5 * np.log(shrunk / square) + 0.5 * value * value / shrunk - 0.5 * centre * centre / square
            there = value + np.sqrt(shrunk) * np.random.standard_normal() if np.random.random() * (1.0 + np.exp(min(-odds, 700.0))) < 1.0 else 0.0
            step = there - now
            if step != 0.0:
                weight[t, e] = there
                for j in range(records):
                    for way in range(2):
                        for other in range(2):
                            pulled[way, j] -= step * met[way, other] * image[other, j]
                        its_image[way, j] += step * image[way, j]
                        gone[j] += step * along[way, j]
                    if place[j] > 0:
                        new[j] -= step * shareable[j, e]
                for a in range(traits):
                    for b in range(traits):
                        whole[a, b] += down[a] * step * whole[e, b]
            if there != 0.0:
                count, total, squares = count + 1, total + there, squares + there * there
        for j in range(records):
            if place[j] > 0:
                effect[j, t if place[j] == 2 else traits + t] = new[j]
            for a in range(t, traits):
                shareable[j, a] += down[a] * gone[j]
                left[j, a] -= reach[a] * (ways[0, a] * its_image[0, j] + ways[1, a] * its_image[1, j])
    multiplied(gram, effect, field)
    return count, total, squares


@compiled(nogil=True, error_model="numpy")
def divided(numbers, columns, effect, inherited, private):
    """Draws which part of each trait's acting share is inherited, a place in ``INHERITED``, none for the first trait, and which part of its new effects is ``private``."""
    traits, slope, nothing = numbers.shape[0], np.empty(numbers.shape[1]), np.empty((0, 0))
    for t in range(traits):
        new = effect[:, t] + effect[:, traits + t]
        alone = np.sum(effect[:, traits + t] != 0.0)
        private[t] = min(max(np.random.beta(1.0 + alone, 1.0 + np.sum(new != 0.0) - alone), 1e-12), LARGEST)
        here = height(numbers[t], columns, new, 1.0 - INHERITED[inherited[t]], slope, nothing, False) if t else 0.0
        for _turn in range(2 if t else 0):
            # Proposed from the prior, which so doesn't weigh it.
            to = 0 if np.random.random() < 0.5 else np.random.randint(1, INHERITED.size)
            there = height(numbers[t], columns, new, 1.0 - INHERITED[to], slope, nothing, False)
            if np.log(np.random.random()) < there - here:
                inherited[t], here = to, there


@compiled(nogil=True, error_model="numpy")
def _drift(slope, whole, scatter):
    """The way along the slope, at most as long as the scatter around it is wide, both measured by ``whole``."""
    along = 0.5 * scatter**2 * np.linalg.solve(whole, slope)
    length = np.sqrt(np.sum(along * (whole @ along)))
    return along * min(1.0, scatter * np.sqrt(slope.size) / max(length, 1e-300))


@compiled(nogil=True, error_model="numpy")
def moved(numbers, columns, effect, part, middle, precision, whole, root):
    """Steps of a trait's numbers given its effects, along their slope and scattered as the inverse of ``whole`` = ``root`` ``root``' says, and one without the slope and of any length.

    Where a law is wide its slope is steep, and a step that follows it all the way overshoots and is refused for ever. So the way along the slope is never longer than the scatter is wide."""
    size, nothing = numbers.size, np.empty((0, 0))
    slope, there_slope = np.empty(size), np.empty(size)
    here = height(numbers, columns, effect, part, slope, nothing, False)
    slope -= precision * (numbers - middle)
    taken = 0
    for scatter in (1.0, 0.3, 0.0):
        guided = scatter > 0.0
        if not guided:
            scatter = np.exp(np.random.uniform(np.log(0.003), 0.0))
        elif not np.all(np.isfinite(slope)):
            continue
        along = _drift(slope, whole, scatter) if guided else np.zeros(size)
        step = along + scatter * np.linalg.solve(root.T, np.random.standard_normal(size))
        there = numbers + step
        found = height(there, columns, effect, part, there_slope, nothing, False)
        there_slope -= precision * (there - middle)
        gain = found - here + 0.5 * np.sum(precision * ((numbers - middle) ** 2 - (there - middle) ** 2))
        if guided:
            if not np.all(np.isfinite(there_slope)):
                continue
            forth, back = step - along, -step - _drift(there_slope, whole, scatter)
            gain += 0.5 * (np.sum(forth * (whole @ forth)) - np.sum(back * (whole @ back))) / scatter**2
        if np.log(np.random.random()) < gain:
            numbers[:], here, taken = there, found, taken + 1
            slope[:] = there_slope
    return taken


@compiled(nogil=True)
def _chosen(log):
    """A place by its log weight."""
    chances = np.cumsum(np.exp(log - log.max()))
    return min(np.searchsorted(chances, np.random.random() * chances[-1]), log.size - 1)


@compiled(nogil=True, error_model="numpy")
def crowded(numbers, members, columns, new, parts, alone, wide, middle, spread, width, odd, shares):
    """One crowd's law of laws given the numbers of its ``members`` and all traits' ``new`` effects [traits, records]: each trait odd or not in each number, the numbers'
    ``middle``, their ``spread`` and a column's ``width`` around 0, both places in ``WIDTHS``; and ``shares``: of odd ones, and of the columns' widths and spreads that are more than next to nothing. A column's two numbers have all but the middle together.

    A spread that is drawn given the numbers hardly ever leaves next to nothing, for the numbers sit where it held them. So each is also drawn together with the numbers, which keep their place in units of it, and
    then the effects weigh it; the middle likewise with all of its crowd."""
    count, choices, traits = columns.shape[1], WIDTHS.size, numbers.shape[0]
    beforehand = np.empty(choices)
    slope, nothing = np.empty(numbers.shape[1]), np.empty((0, 0))
    odd_ones = 0
    for i in range(3 + count):
        column = i >= 3
        places = np.array([i, i + count]) if column else np.array([i])
        unit = 1.0 if column else wide[i]
        beforehand[1:] = np.log(MATTERS)
        beforehand[0] = np.log((1.0 - shares[1]) / shares[1])
        if not column:
            beforehand[~DIFFER] = -np.inf
        for t in members:
            log = np.array([np.log(1.0 - shares[0]), np.log(shares[0])])
            for d in places:
                log[0] -= np.log(WIDTHS[spread[i]] * unit) + 0.5 * ((numbers[t, d] - middle[d]) / (WIDTHS[spread[i]] * unit)) ** 2
                log[1] -= np.log(unit) + 0.5 * ((numbers[t, d] - alone[d]) / unit) ** 2
            odd[t, i] = members.size > 1 and _chosen(log) == 1
            odd_ones += odd[t, i]
        log = beforehand.copy()
        for d in places:
            its, around = WIDTHS[spread[i]] * unit, WIDTHS[width[i - 3]] if column else unit
            tight, pull = around**-2.0, alone[d] * around**-2.0
            for t in members:
                if not odd[t, i]:
                    tight += its**-2.0
                    pull += numbers[t, d] * its**-2.0
            middle[d] = pull / tight + np.random.standard_normal() / np.sqrt(tight)
            for t in members:
                if not odd[t, i]:
                    log -= np.log(WIDTHS) + 0.5 * ((numbers[t, d] - middle[d]) / (WIDTHS * unit)) ** 2
        spread[i] = _chosen(log)
        if column:
            log = beforehand.copy()
            for d in places:
                log -= np.log(WIDTHS) + 0.5 * (middle[d] / WIDTHS) ** 2
            width[i - 3] = _chosen(log)
    here = np.zeros(traits)
    for t in members:
        here[t] = height(numbers[t], columns, new[t], parts[t], slope, nothing, False)
    for what in range(3):
        i = np.random.randint(3, 3 + count) if what == 1 and count else np.random.randint(3 + count)
        if what == 1 and not count:
            continue
        column = i >= 3
        places = np.array([i, i + count]) if column else np.array([i])
        beforehand[1:] = np.log(MATTERS)
        beforehand[0] = np.log((1.0 - shares[1]) / shares[1])
        if not column:
            beforehand[~DIFFER] = -np.inf
        to, there, its, gain = np.random.randint(choices), numbers.copy(), middle.copy(), 0.0
        for d in places:
            if what == 0:
                for t in members:
                    if not odd[t, i]:
                        there[t, d] = middle[d] + (numbers[t, d] - middle[d]) * WIDTHS[to] / WIDTHS[spread[i]]
            elif what == 1:
                its[d] = middle[d] * WIDTHS[to] / WIDTHS[width[i - 3]]
            else:
                around = WIDTHS[width[i - 3]] if column else wide[i]
                its[d] = middle[d] + np.random.choice(np.array([0.1, 0.5])) * around * np.random.standard_normal()
                gain += 0.5 * (((middle[d] - alone[d]) / around) ** 2 - ((its[d] - alone[d]) / around) ** 2)
            if what:
                for t in members:
                    if not odd[t, i]:
                        there[t, d] += its[d] - middle[d]
        if what < 2:
            gain += beforehand[to] - beforehand[spread[i] if what == 0 else width[i - 3]]
        if gain == -np.inf:
            continue
        found = here.copy()
        for t in members:
            if not odd[t, i]:
                found[t] = height(there[t], columns, new[t], parts[t], slope, nothing, False)
                gain += found[t] - here[t]
        if np.log(np.random.random()) < gain:
            numbers[:], middle[:], here = there, its, found
            if what == 0:
                spread[i] = to
            elif what == 1:
                width[i - 3] = to
    every = members.size * (3 + count) if members.size > 1 else 0
    more = np.sum(spread[3:] > 0) + np.sum(width > 0)
    shares[0] = min(max(np.random.beta(1.0 + odd_ones, 1.0 + every - odd_ones), 1e-9), 1.0 - 1e-9)
    shares[1] = min(max(np.random.beta(1.0 + more, 1.0 + 2 * count - more), 1e-9), 1.0 - 1e-9)


@compiled(nogil=True, error_model="numpy")
def _law_at(numbers, columns, j):
    """A record's chance to act, the middle of its log variance if it does, and the width."""
    count, width = columns.shape[1], np.exp(numbers[2])
    odds, place = numbers[0], numbers[1] + np.log1p(np.exp(-numbers[0])) - 0.5 * width * width
    for k in range(count):
        odds += columns[j, k] * numbers[3 + k]
        place += columns[j, k] * numbers[3 + count + k]
    return min(1.0 / (1.0 + np.exp(-odds)), LARGEST), place, width


@compiled(nogil=True, error_model="numpy")
def ranked(numbers, columns, effect, parts, private, relations, rank, node, normal, alone):
    """What the effects are made of, given them [records, traits]: the rank that says whether one acts, its node, its size in units of its law, and whether it is private. Those that don't act get theirs
    from the prior."""
    traits, nodes = numbers.shape[0], NODES.size
    log, upto = np.empty(nodes), np.cumsum(SHARES)
    for t in range(traits):
        for j in range(columns.shape[0]):
            chance, place, width = _law_at(numbers[t], columns, j)
            chance *= parts[t]
            value = effect[j, t] + (effect[j, traits + t] if relations else 0.0)
            if value != 0.0:
                rank[j, t] = chance * np.random.random()
                alone[j, t] = relations and effect[j, traits + t] != 0.0
                for m in range(nodes):
                    log[m] = np.log(SHARES[m]) - 0.5 * (place + width * NODES[m]) - 0.5 * value * value * np.exp(-place - width * NODES[m])
                weights = np.cumsum(np.exp(log - log.max()))
                m = min(np.searchsorted(weights, weights[-1] * np.random.random()), nodes - 1)
                normal[j, t] = value * np.exp(-0.5 * (place + width * NODES[m]))
            else:
                rank[j, t] = chance + (1.0 - chance) * np.random.random()
                alone[j, t] = relations and np.random.random() < private[t]
                m = min(np.searchsorted(upto, upto[-1] * np.random.random()), nodes - 1)
                normal[j, t] = np.random.standard_normal()
            node[j, t] = m


@compiled(nogil=True, error_model="numpy")
def carried(gram, effect, field, said, across, there, which, columns, parts, rank, node, normal, alone, change, product):
    """The change of the log likelihood if the traits ``which`` had the numbers ``there`` and their effects went along; ``change`` and ``product`` = gram x ``change`` [records, effects] get what would change."""
    size, traits, kinds = gram.shape[1], there.shape[0], effect.shape[1]
    change[:] = 0.0
    product[:] = 0.0
    for t in which:
        for j in range(effect.shape[0]):
            chance, place, width = _law_at(there[t], columns, j)
            value = normal[j, t] * np.exp(0.5 * (place + width * NODES[node[j, t]])) if rank[j, t] < chance * parts[t] else 0.0
            u = traits + t if alone[j, t] else t
            change[j, u] = value - effect[j, u]
    for u in range(kinds):
        for j in range(effect.shape[0]):
            if change[j, u] != 0.0:
                first = j - j % size
                for i in range(size):
                    product[first + i, u] += gram[j // size, j % size, i] * change[j, u]
    gain = 0.0
    for u in range(kinds):
        for j in range(effect.shape[0]):
            if change[j, u] != 0.0:
                gain += said[j, u] * change[j, u]
                for v in range(kinds):
                    gain -= across[u, v] * change[j, u] * (field[j, v] + 0.5 * product[j, v])
    return gain


def _far(rng: np.random.Generator) -> float:
    """How far a move goes, in units of the prior's spread: from a small step to right across it."""
    return np.exp(rng.uniform(np.log(0.03), np.log(2.0)))


@dataclass(frozen=True)
class Data:
    """What a fit sees, the traits in their order."""

    gram: np.ndarray
    """[blocks, records, records]"""
    score: np.ndarray
    """[records, traits] = gram x effects x ``reach`` and chance errors of covariance gram x ``errors``"""
    reach: np.ndarray
    errors: np.ndarray
    columns: np.ndarray
    """[records, columns]"""


@dataclass(frozen=True)
class Truth:
    """All that ``told`` is told, and the traits' effects [records, traits]. ``columns``: those that the effects were drawn by."""

    columns: np.ndarray
    numbers: np.ndarray
    weight: np.ndarray
    parts: np.ndarray
    """[traits]: how much of the acting share is new"""
    private: np.ndarray
    """[traits]: how much of the new effects isn't passed on"""
    effects: np.ndarray
    variance: np.ndarray
    """[traits]: what a trait's effects are expected to explain."""


class Chain:
    """The one model's chain. ``crowds`` [traits] names each trait's crowd, and without ``relations`` no trait has anything from another."""

    def __init__(self, data: Data, crowds: np.ndarray, relations: bool, seed: int, high: bool = False, along: bool = True, alone_odds: float = ALONE_ODDS, wide: np.ndarray = ALONE) -> None:
        records, traits = data.score.shape
        count, rng = data.columns.shape[1], np.random.default_rng(seed)
        self.data, self.relations, self.along, self.rng, self.wide = data, relations, along, rng, wide
        self.crowds = [np.flatnonzero(crowds == one) for one in np.unique(crowds)]
        self.precision = np.linalg.inv(data.errors)
        squares = float(np.square(data.gram).sum())
        levels = np.log([level_of(float((np.square(own) / error - 1.0).sum()), squares, reach**2 / error) for own, reach, error in zip(data.score.T, data.reach, np.diag(data.errors))])
        self.alone = np.zeros((traits, 3 + 2 * count))
        self.alone[:, 0] = alone_odds
        for own in self.crowds:
            self.alone[own, 1] = levels[own].mean()
        self.numbers = self.alone.copy()
        self.numbers[:, 0], start = logit(0.5 if high else 0.003), WIDTHS.size // 2 if high else 0
        self.middle = self.numbers.copy()  # a crowd's stands at each of its members
        self.spread, self.width = np.full((traits, 3 + count), WIDTHS.size // 2), np.full((traits, count), start)
        self.spread[:, 3:] = start
        self.odd, self.shares = np.zeros((traits, 3 + count), dtype=np.bool_), np.full((traits, 2), 0.5)
        self.shares[:, 0] = 0.1
        self.weight = np.tril(np.full((traits, traits), 0.7 if high and relations else 0.0), -1)
        self.often, self.centre, self.square = 1.0 / traits, 0.0, 0.25
        self.inherited, self.private = np.zeros(traits, dtype=np.int64), np.full(traits, 0.5)
        self.effect = np.zeros((records, (1 + relations) * traits))
        self.field, self.expected = np.zeros_like(self.effect), np.zeros_like(self.effect)
        self.seen, self.times, self.taken = np.zeros((traits, 3 + 2 * count, 3 + 2 * count)), 0.0, 0
        seeded(int(rng.integers(2**31)))

    @property
    def parts(self) -> np.ndarray:
        """How much of each trait's acting share is new."""
        return 1.0 - INHERITED[self.inherited]

    @property
    def kinds(self) -> np.ndarray:
        """How much of each trait's new effects is passed on, and how much is private [traits, kinds]."""
        return np.column_stack([1.0 - self.private, self.private]) if self.relations else np.ones((len(self.numbers), 1))

    @property
    def new(self) -> np.ndarray:
        """[traits, records]"""
        traits = len(self.weight)
        return np.ascontiguousarray((self.effect[:, :traits] + self.effect[:, traits:] if self.relations else self.effect).T)

    @property
    def made(self) -> np.ndarray:
        """The traits' effects from the new ones, first those that are passed on [traits, effects]."""
        traits = len(self.weight)
        return np.hstack([np.linalg.inv(np.eye(traits) - self.weight), np.eye(traits)]) if self.relations else np.eye(traits)

    def prior(self) -> tuple[np.ndarray, np.ndarray]:
        """The middle and the precision of every trait's numbers [traits, numbers]."""
        count = self.width.shape[1]
        places = np.concatenate([np.arange(3 + count), np.arange(3, 3 + count)])
        units = np.concatenate([self.wide, np.ones(2 * count)])
        odd = self.odd[:, places]
        return np.where(odd, self.alone, self.middle), np.where(odd, units, WIDTHS[self.spread[:, places]] * units) ** -2.0

    def said(self) -> tuple[np.ndarray, np.ndarray]:
        """What the data say about each effect at each record, and how much two effects at one record overlap."""
        data, made = self.data, self.made
        reading = (made.T * data.reach) @ self.precision
        return np.ascontiguousarray(data.score @ reading.T), np.ascontiguousarray(reading @ (data.reach[:, None] * made))

    def draw_effects(self) -> np.ndarray:
        """A sweep, and the effects' means in it [records, traits]."""
        data = self.data
        said, across = self.said()
        chances, variance, factors = laws(self.numbers, data.columns)
        self.expected[:] = 0.0
        swept(data.gram, said, across, chances * self.parts, self.kinds, variance, factors, self.effect, self.field, self.expected)
        return self.expected @ self.made.T

    def draw_sizes(self) -> None:
        middle, precision = self.prior()
        resized(self.data.gram, self.effect, self.field, *self.said(), self.numbers, middle, precision)

    def draw_relations(self) -> None:
        data, traits = self.data, len(self.weight)
        for together in (self.along, False):
            _chances, variance, factors = laws(self.numbers, data.columns)
            count, total, squares = related(
                data.gram, data.score, data.reach, self.precision, self.weight, self.made[:, :traits].copy(), self.effect, self.field, variance, factors, self.often, self.centre, self.square, together,
            )
            # Before the data each trait has about one relative, with a weight of .5 or so.
            pairs = traits * (traits - 1) // 2
            self.often = float(np.clip(self.rng.beta(1.0 + count, traits - 1.0 + pairs - count), 1e-12, 1.0 - 1e-12))
            self.square = 0.5 * (0.25 + squares - total**2 / (1.0 + count)) / self.rng.gamma(0.5 * (1.0 + count))
            self.centre = total / (1.0 + count) + np.sqrt(self.square / (1.0 + count)) * self.rng.standard_normal()
        divided(self.numbers, data.columns, self.effect, self.inherited, self.private)

    def draw_laws(self, look: bool = False) -> None:
        """``look``: what the effects say about the numbers is still being measured, for the length of the steps. Not once something is kept."""
        columns, parts, new, traits = self.data.columns, self.parts, self.new, len(self.numbers)
        slope = np.empty(self.numbers.shape[1])
        if look:
            self.seen, self.times = 0.95 * self.seen, 0.95 * self.times + 1.0
            for t in range(traits):
                own = np.empty_like(self.seen[t])
                height(self.numbers[t], columns, new[t], parts[t], slope, own, True)
                if np.isfinite(own).all():
                    self.seen[t] += own
        middle, precision = self.prior()
        for t in range(traits):
            whole = self.seen[t] / self.times + np.diag(precision[t])
            whole[np.diag_indices(len(whole))] *= 1.0 + 1e-9  # one steep record must not drown the rest in rounding
            self.taken += moved(self.numbers[t], columns, new[t], parts[t], middle[t], precision[t], whole, np.linalg.cholesky(whole))

    def draw_crowds(self) -> None:
        parts, new = self.parts, self.new
        for own in self.crowds:
            first = own[0]
            crowded(self.numbers, own, self.data.columns, new, parts, self.alone[first], self.wide, self.middle[first], self.spread[first], self.width[first], self.odd, self.shares[first])
            for of_crowd in (self.middle, self.spread, self.width, self.shares):
                of_crowd[own] = of_crowd[first]

    def draw_carried(self) -> None:
        """The laws again, but with effects that go along: each keeps its rank under its law and its size in the law's units while the law moves, and the data judge it. When a crowd moves, the strong traits'
        effects may stay, which their density judges; how many go is drawn each time, the weakest first."""
        columns, rng, (traits, size) = self.data.columns, self.rng, self.numbers.shape
        count, records = (size - 3) // 2, len(self.effect)
        said = self.said()
        made_of = np.empty((records, traits)), np.empty((records, traits), dtype=np.int64), np.empty((records, traits)), np.zeros((records, traits), dtype=np.bool_)
        ranked(self.numbers, columns, self.effect, self.parts, np.asarray(self.private, dtype=float), self.relations, *made_of)
        middle, precision = self.prior()
        for t in range(traits):
            for _time in range(CARRIED):
                # The numbers that move and how far don't depend on where they are.
                kind = rng.integers(4)
                moves = np.arange(size) if kind == 0 else np.arange(3) if kind == 1 or not count else (3 + np.array([0, count]) + rng.integers(count))
                there, far = self.numbers.copy(), _far(rng)
                if kind == 3:  # few records with effects alike, or many with very unequal ones: nearly the same trait
                    there[t, [0, 2]] += far * rng.standard_normal() / np.sqrt(precision[t, 0]) * np.array([1.0, rng.uniform(0.0, 0.6)])
                else:
                    there[t, moves] += far * rng.standard_normal(moves.size) / np.sqrt(precision[t, moves])
                gain = 0.5 * np.sum(precision[t] * ((self.numbers[t] - middle[t]) ** 2 - (there[t] - middle[t]) ** 2))
                self._goes(there, np.array([t]), gain, said, made_of)
        for own in self.crowds:
            if len(own) > 1:
                for _time in range(2 * CARRIED):
                    self._crowd_goes(own, said, made_of)

    def _crowd_goes(self, own: np.ndarray, said: tuple, made_of: tuple) -> None:
        """A middle of the crowd's law of laws, a spread, or the middles of odds and width at once, with the numbers of all its traits that aren't odd in it."""
        rng, first, count = self.rng, own[0], self.width.shape[1]
        i, what = rng.integers(3) if rng.random() < 0.5 or not count else 3 + rng.integers(count), rng.integers(3)
        there, its, gain = self.numbers.copy(), self.middle[first].copy(), 0.0
        if what == 2:
            shift = _far(rng) * self.wide[0] * rng.standard_normal() * np.array([1.0, rng.uniform(0.0, 0.6)])
            for d, by in zip((0, 2), shift):
                its[d] += by
                gain += 0.5 * ((self.middle[first, d] - self.alone[first, d]) ** 2 - (its[d] - self.alone[first, d]) ** 2) / self.wide[d] ** 2
                there[own[~self.odd[own, d]], d] += by
            if self._goes(there, own, gain, said, made_of):
                self.middle[own] = its
            return
        column, unit = i >= 3, 1.0 if i >= 3 else self.wide[i]
        places, with_it, to = np.array([i, i + count]) if column else np.array([i]), own[~self.odd[own, i]], rng.integers(WIDTHS.size)
        if what == 0:
            around = WIDTHS[self.width[first, i - 3]] if column else unit
            its[places] += _far(rng) * around * rng.standard_normal(places.size)
            gain += 0.5 * np.sum(((self.middle[first, places] - self.alone[first, places]) ** 2 - (its[places] - self.alone[first, places]) ** 2) / around**2)
            there[np.ix_(with_it, places)] += its[places] - self.middle[first, places]
            if self._goes(there, with_it, gain, said, made_of):
                self.middle[own] = its
            return
        before = np.concatenate([[np.log((1.0 - self.shares[first, 1]) / self.shares[first, 1])], np.log(MATTERS)])
        if not column:
            before[~DIFFER] = -np.inf
        if before[to] == -np.inf:
            return
        gain += before[to] - before[self.spread[first, i]]
        there[np.ix_(with_it, places)] = its[places] + (self.numbers[np.ix_(with_it, places)] - its[places]) * WIDTHS[to] / WIDTHS[self.spread[first, i]]
        if self._goes(there, with_it, gain, said, made_of):
            self.spread[own, i] = to

    def _goes(self, there: np.ndarray, which: np.ndarray, gain: float, said: tuple, made_of: tuple) -> bool:
        """Whether the traits ``which`` take the numbers ``there``, whose prior is ``gain`` better. Which effects go along is no matter of the state, so the posterior stays as it is."""
        data, parts, order, many = self.data, self.parts, which, len(which)
        if many > 1:
            order = which[np.argsort(data.reach[which] ** 2 / np.diag(data.errors)[which], kind="stable")]
            many = int(self.rng.integers(many + 1))
        go, stay = order[:many], order[many:]
        if len(stay):
            new, slope, nothing = self.new, np.empty(self.numbers.shape[1]), np.empty((0, 0))
            for t in stay:
                gain += height(there[t], data.columns, new[t], parts[t], slope, nothing, False) - height(self.numbers[t], data.columns, new[t], parts[t], slope, nothing, False)
        change, product = np.empty_like(self.effect), np.empty_like(self.effect)
        gain += carried(data.gram, self.effect, self.field, *said, there, go, data.columns, parts, *made_of, change, product)
        if not np.log(self.rng.random()) < gain:
            return False
        self.effect += change
        self.field += product
        self.numbers[which] = there[which]
        if len(stay):  # their effects have another rank under the new law
            ranked(self.numbers, data.columns, self.effect, parts, np.asarray(self.private, dtype=float), self.relations, *made_of)
        return True

    def sweep(self, look: bool = False) -> np.ndarray:
        means = self.draw_effects()
        self.draw_sizes()
        if self.relations:
            self.draw_relations()
        self.draw_laws(look)
        self.draw_crowds()
        self.draw_carried()
        return means

    def factors(self) -> np.ndarray:
        """What each column does to the log of the expected variance of a trait's new effects [traits, columns]."""
        count = self.width.shape[1]
        return self.numbers[:, 3 : 3 + count] * expit(-self.numbers[:, :1]) + self.numbers[:, 3 + count :]


def laws(numbers: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every record's chance to act and the middle of its variance if it does [records, traits], and the nodes' factors of that [traits, nodes]."""
    count, width = columns.shape[1], np.exp(numbers[:, 2])
    first = numbers[:, 1] + np.log1p(np.exp(-numbers[:, 0])) - 0.5 * width**2
    return np.minimum(expit(numbers[:, 0] + columns @ numbers[:, 3 : 3 + count].T), LARGEST), np.exp(first + columns @ numbers[:, 3 + count :].T), np.exp(width[:, None] * NODES)


SCENARIOS = {
    "half shared": {"shared": 0.5}, "quarter shared": {"shared": 0.25}, "nothing shared": {}, "half shared, useless columns": {"shared": 0.5, "columns": "useless"},
    "every trait different": {"columns": "different", "shares": "different"}, "all weak, one strong column": {"strengths": 0.2, "columns": "strong"}, "half without signal": {"silent": True, "environment": 0.6},
}
"""``columns``: the fit gets others than the effects were drawn by, or every trait has its own direction in them, or one rare column that raises the variance twentyfold. ``shares``: from 3 in 1,000 to nine tenths of the
records act. ``environment``: how the noise of two traits goes together."""


def simulated(records: int, seed: int, shared: float = 0.0, columns: str = "common", shares: str = "alike", strengths: float | None = None, silent: bool = False, environment: float = 0.3) -> tuple[Data, Truth]:
    """Eight traits in two families. The first trait of each passes the ``shared`` part of its effects on to the other three."""
    rng, traits, blocks = np.random.default_rng([seed, 17]), STRENGTHS.size, records // BLOCK
    signs = rng.choice([-1.0, 1.0], (blocks, BLOCK))
    gram = rng.uniform(0.3, 0.9, blocks)[:, None, None] ** np.abs(np.subtract.outer(np.arange(BLOCK), np.arange(BLOCK))) * signs[:, :, None] * signs[:, None, :]
    # The third goes along with the first and does nothing, like the last.
    first, second, third = rng.random(records) < 0.2, rng.random(records) < 0.05, rng.random(records) < 0.1
    raw = np.column_stack([first, second, np.where(rng.random(records) < 0.5, first, third), rng.standard_normal(records)]).astype(float)
    spread = raw.std(axis=0)
    seen = (raw - raw.mean(axis=0)) / spread
    numbers = np.zeros((traits, 3 + 2 * 4))
    numbers[:, 0] = logit(np.exp(rng.uniform(np.log(0.003), np.log(0.9), traits))) if shares == "different" else logit(0.03) + 0.5 * rng.standard_normal(traits)
    way = rng.choice([-1.0, 1.0], (traits, 2)) if columns == "different" else np.ones((traits, 2))
    numbers[:, 2] = 0.15 * rng.standard_normal(traits)
    numbers[:, 3] = way[:, 0] * (0.0 if columns == "strong" else np.log(6.0)) * spread[0]
    numbers[:, 3 + 4 + 1] = way[:, 1] * np.log(20.0 if columns == "strong" else 6.0) * spread[1]
    chances, variance, factors = laws(numbers, seen)
    explains = HERITABILITY * np.exp(0.3 * rng.standard_normal(traits))
    numbers[:, 1] += np.log(explains / ((chances * variance).sum(axis=0) * (factors @ SHARES)))
    chances, variance, factors = laws(numbers, seen)
    weight, parts, private = np.zeros((traits, traits)), np.full(traits, 1.0 - shared), np.ones(traits)
    parts[:2], private[:2] = 1.0, 1.0 - shared
    for t in range(2, traits):
        weight[t, t % 2] = np.sqrt(explains[t] / explains[t % 2]) * np.exp(0.1 * rng.standard_normal()) if shared else 0.0
    sizes = np.sqrt(variance) * np.exp(0.5 * np.exp(numbers[:, 2]) * rng.choice(NODES, (records, traits), p=SHARES))
    new = np.where(rng.random((records, traits)) < parts * chances, sizes * rng.standard_normal((records, traits)), 0.0)
    alone = rng.random((records, traits)) < private
    if silent:
        new[:, [2, 3, 5, 6]] = 0.0
        explains[[2, 3, 5, 6]] = 0.0
        numbers[[2, 3, 5, 6], 1] -= 40.0
    effects = np.where(alone, 0.0, new) @ np.linalg.inv(np.eye(traits) - weight).T + np.where(alone, new, 0.0)
    pieces = records**2 / np.square(gram).sum()
    reach = np.sqrt((STRENGTHS if strengths is None else np.full(traits, strengths)) * pieces / HERITABILITY)
    together = np.isin(np.arange(traits), [0, 3, 4, 7])
    errors = np.where(np.equal.outer(together, together), environment, 0.0) + (1.0 - environment) * np.eye(traits)
    noise = np.einsum("bij,bjt->bit", np.linalg.cholesky(gram), rng.standard_normal((blocks, BLOCK, traits))) @ np.linalg.cholesky(errors).T
    score = (np.einsum("bij,bjt->bit", gram, effects.reshape(blocks, BLOCK, traits)) * reach + noise).reshape(records, traits)
    given = seen[rng.permutation(records)] if columns == "useless" else seen
    return Data(np.ascontiguousarray(gram), score, reach, errors, given), Truth(seen, numbers, weight, parts, private, effects, explains)


ARMS = {
    "alone": (), "columns": ("columns",), "crowd": ("crowd",), "errors": ("errors",), "relations": ("errors", "relations", "along"), "one model": ("columns", "crowd", "errors", "relations", "along"),
    "one without columns": ("crowd", "errors", "relations", "along"), "one without crowd": ("columns", "errors", "relations", "along"), "one without along": ("columns", "crowd", "errors", "relations"),
}
"""What a fit has: the columns, one crowd of all traits, the errors that go together, relations, and their step that takes a trait's new effects along. Without ``errors`` every trait is fitted as if the others were
other people."""


EVERY = ("ridge", *ARMS, "told")


def scored(data: Data, truth: Truth, means: np.ndarray, draws: np.ndarray | None, seed: int) -> pd.DataFrame:
    """From the effects' ``means`` [records, traits] and ``draws`` of them [draws, records, traits]."""
    blocks, traits = len(data.gram), means.shape[1]

    def product(one: np.ndarray, other: np.ndarray) -> np.ndarray:
        return np.einsum("bit,bij,bjt->t", one.reshape(blocks, BLOCK, traits), data.gram, other.reshape(blocks, BLOCK, traits), optimize=True)

    own, met, whole = product(means, means), product(means, truth.effects), product(truth.effects, truth.effects)
    inside = np.full(traits, np.nan)
    if draws is not None:
        normal = np.random.default_rng([seed, 29]).standard_normal((PEOPLE, blocks, BLOCK))
        people = np.einsum("pbj,bij->pbi", normal, np.linalg.cholesky(data.gram)).reshape(PEOPLE, -1)
        values, real = np.einsum("pj,djt->dpt", people, draws, optimize=True), people @ truth.effects
        far = student.ppf(0.95, len(draws) - 1) * np.sqrt(1.0 + 1.0 / len(draws)) * values.std(axis=0, ddof=1)
        inside = (np.abs(real - values.mean(axis=0)) <= far).mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.DataFrame({"trait": np.arange(traits), "r2": np.where(whole > 0.0, met**2 / (own * whole), np.nan), "slope": met / own, "varies": own / HERITABILITY, "inside": inside})


def fitted(data: Data, truth: Truth, arm: str, sweeps: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rows of one arm, one for each trait, and what it says of each column."""
    records, traits = data.score.shape
    if arm == "ridge":
        means = np.empty((records, traits))
        for t in range(traits):
            each = max(truth.variance[t], 1e-6) / records
            whole = data.reach[t] ** 2 * data.gram + np.eye(BLOCK) / each
            means[:, t] = np.linalg.solve(whole, data.reach[t] * data.score[:, t].reshape(-1, BLOCK, 1)).ravel()
        return scored(data, truth, means, None, seed), pd.DataFrame()
    burn, sums, kept, logs = sweeps // 2, [], [], []
    for high in (False, True):
        if arm == "told":
            chain = Told(data, truth, seed + high)
        else:
            has = ARMS[arm]
            sees = replace(data, columns=data.columns if "columns" in has else np.empty((records, 0)), errors=data.errors if "errors" in has else np.diag(np.diag(data.errors)))
            chain = Chain(sees, np.zeros(traits, dtype=int) if "crowd" in has else np.arange(traits), "relations" in has, seed + high, high, "along" in has)
        total = np.zeros((records, traits))
        for turn in range(-burn, sweeps):
            means = chain.sweep(turn < 0)
            if turn >= 0:
                total += means / sweeps
                logs.append(chain.factors())
                if turn % (2 * sweeps // KEPT) == 0:
                    kept.append(chain.effect @ chain.made.T)
        sums.append(total)
    rows = scored(data, truth, 0.5 * (sums[0] + sums[1]), np.array(kept), seed)
    one, other = (scored(data, truth, own, None, seed)["r2"] for own in sums)
    rows["apart"] = np.abs(one - other)
    logs = np.array(logs)
    if not logs.shape[2]:
        return rows, pd.DataFrame()
    low, high_end = np.quantile(logs, [0.025, 0.975], axis=0)
    count = truth.columns.shape[1]
    true = truth.numbers[:, 3 : 3 + count] * expit(-truth.numbers[:, :1]) + truth.numbers[:, 3 + count :]
    if data.columns is not truth.columns:
        true = np.zeros_like(true)
    which = np.indices(true.shape)
    return rows, pd.DataFrame({"trait": which[0].ravel(), "column": which[1].ravel(), "true": true.ravel(), "mean": logs.mean(axis=0).ravel(), "low": low.ravel(), "high": high_end.ravel()})


class Told(Chain):
    """The chain that knows the laws, the relations and the parts."""

    def __init__(self, data: Data, truth: Truth, seed: int) -> None:
        super().__init__(replace(data, columns=truth.columns), np.zeros(len(data.reach), dtype=int), True, seed)
        self.numbers, self.weight, self.private, self._parts = truth.numbers.copy(), truth.weight.copy(), truth.private, truth.parts

    @property
    def parts(self) -> np.ndarray:
        return self._parts

    def sweep(self, look: bool = False) -> np.ndarray:
        return self.draw_effects()


COLUMNS = "apart", "inside", "varies", "strength"
TABLES = {"columns": ("column", "true", "mean", "low", "high")}
"""What an arm says of each column of the records, trait by trait."""


def settings(text: str) -> list[str]:
    moved = {"records": "2000", "sweeps": "1000"} | dict(word.split("=") for word in text.split() if "=" in word)
    name = " ".join(word for word in text.split() if "=" not in word)
    if name not in ("every", *SCENARIOS) or len(moved) > 2:
        raise SystemExit(f"{text!r} isn't one of {', '.join(('every', *SCENARIOS))} with records= and sweeps=")
    return [" ".join([scenario, *(f"{knob}={value}" for knob, value in moved.items())]) for scenario in (SCENARIOS if name == "every" else (name,))]


def study(name: str, seed: int, _data: Path | None) -> tuple[Data, Truth, int, int]:
    """What ``simulated`` makes, the sweeps and the seed of the chains."""
    *scenario, records, sweeps = name.split()
    return *simulated(int(records.removeprefix("records=")), seed, **SCENARIOS[" ".join(scenario)]), int(sweeps.removeprefix("sweeps=")), 1000 * seed + 7


def facts(study: tuple[Data, Truth, int, int]) -> dict[str, int]:
    return dict(zip(("records", "traits"), study[0].score.shape))


def arm_scores(arm: str, study: tuple[Data, Truth, int, int], _keep: Path | None, _threads: int) -> list[dict[str, object]]:
    began, data = time.perf_counter(), study[0]
    rows, columns = fitted(*study[:2], arm, *study[2:])
    rows = rows.assign(strength=np.round(data.reach**2 * HERITABILITY * np.square(data.gram).sum() / len(data.score) ** 2, 3), seconds=time.perf_counter() - began)
    return [row | {"columns": columns[columns["trait"] == row["trait"]].to_dict("records") if len(columns) else []} for row in rows.to_dict("records")]


METHODS = {arm: partial(arm_scores, arm) for arm in EVERY}


def table(folder: Path) -> str:
    """Means over the data sets, and the one model less each other arm with the standard error of the pairs, for the traits of each strength. A data set counts once: its traits have the same people.
    The slope is that of all traits of a strength together, since a trait's own says nothing where its score hardly varies."""
    rows, factors = (pd.read_csv(folder / f"{name}.tsv", sep="\t") for name in ("fits", "columns"))
    rows = rows.assign(seed=rows["seed"].str.partition(":")[0], met=rows["slope"] * rows["varies"])
    text = []
    for name, its in rows.groupby("scenario", sort=False):
        count, arms = its["seed"].nunique(), [arm for arm in EVERY if arm in set(its.loc[its["strength"].notna(), "method"])]
        text += [f"\n### {name}, {count} data sets\n", "| people x h2 a piece | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
        by = its.groupby(["strength", "seed", "method"])[["r2", "inside", "apart", "varies"]].mean().unstack("method")
        for strength, own in sorted(by.groupby(level="strength"), reverse=True):
            text.append(f"| {strength:g} | " + " | ".join(f"{own['r2'][arm].mean():.4f}" for arm in arms) + " |")
        if "one model" in arms:
            text += ["\n| one model less | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
        for strength, own in sorted(by.groupby(level="strength"), reverse=True) if "one model" in arms else []:
            differences = {arm: own["r2"]["one model"] - own["r2"][arm] for arm in arms}
            text.append(f"| {strength:g} | " + " | ".join(f"{one.mean():+.4f} ({one.std(ddof=1) / np.sqrt(one.count()):.4f})" if count > 1 else f"{one.mean():+.4f}" for one in differences.values()) + " |")
        overall, sums = by.groupby(level="strength").mean(), its.groupby(["strength", "method"])[["met", "varies"]].sum()
        for what, own in {"slope": (sums["met"] / sums["varies"]).unstack("method"), **{what: overall[what] for what in ("inside", "apart", "varies")}}.items():
            text.append(f"\n{what}: " + "; ".join(f"{arm} " + ", ".join(f"{own[arm][strength]:.3f}" for strength in sorted(own.index, reverse=True)) for arm in ("alone", "errors", "relations", "one model", "told") if arm in own))
        text.append("\nseconds: " + ", ".join(f"{arm} {seconds:.0f}" for arm, seconds in its.groupby("method")["seconds"].mean().items()))
        if len(failed := its[its["note"].notna()]):
            text.append("\nwithout a score, and left out: " + ", ".join(f"{arm} in data set {seed}" for arm, seed in sorted(set(zip(failed["method"], failed["seed"])))))
        columns = factors[(factors["scenario"] == name) & (factors["method"] != "told")].reset_index(drop=True)
        for arm, own in columns.groupby("method"):
            good = (own["low"] <= own["true"]) & (own["true"] <= own["high"])
            text.append(f"\ncolumns, {arm}: " + "; ".join(f"{int(column)}: true {one['true'].mean():+.2f}, found {one['mean'].mean():+.2f}, error {np.sqrt(np.square(one['mean'] - one['true']).mean()):.2f}, inside {good[one.index].mean():.2f}"
                                                        for column, one in own.groupby("column")))
    return "\n".join(text)


if __name__ == "__main__":
    print(table(Path(sys.argv[1])))
