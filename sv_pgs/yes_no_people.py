"""What the people of yes/no traits say themselves of where their chains stand and of the steps that these propose at a piece (``yes_no_chains``).

A chain's log odds are what its weighted residual says, the covariates' best part by the written likelihood in it, and beside that how far their coefficients are from the best. The people's own likelihood,
with a weak prior of everybody's log odds, has a slope in each record there (``slopes_there``), and takes all steps of a piece or leaves them (``move_if``)."""
from __future__ import annotations

from typing import NamedTuple

import numba
import numpy as np

from sv_pgs.compiled import compiled
from sv_pgs.exponentials import exponential, logarithm
from sv_pgs.host_kernels import launch, row_sums
from sv_pgs.lanes import LANES, every, larger, read, size_of, where, write
from sv_pgs.piece_sweeps import _SAMPLES, _beside, _Genotypes, _look_up


class People(NamedTuple):
    """The people of some chains of yes/no traits, as ``_ask`` takes them: by trait, of everybody the label's sign, 0 for one who doesn't count, the response times the weight, and 1 over the weight [people, traits, 3];
    the place and the strength of its weak prior [traits, 2]. ``of`` [chains]: each one's trait here. ``beside`` [places, chains]: how far the covariates' coefficients are from the best in the metric of what the likelihood is
    written about, and ``led``: how far of that the people's own slope there leads (``_led``). The rest stays while effects move. ``slope`` [people, chains] is room for that slope."""

    said: np.ndarray
    weak: np.ndarray
    of: np.ndarray
    beside: np.ndarray
    led: np.ndarray
    slope: np.ndarray

    def of_chains(self, chains: np.ndarray) -> People:
        return self._replace(of=self.of[chains], beside=np.ascontiguousarray(self.beside[:, chains]), led=np.ascontiguousarray(self.led[:, chains]), slope=np.empty((len(self.slope), chains.size), dtype=np.float32))


class Adjusting(NamedTuple):
    """The ``covariates`` of some chains, and by chain which are its ``owns`` [chains, places], the first ``counts`` of them, and the ``factors`` F, as ``_move`` has them."""

    covariates: np.ndarray
    owns: np.ndarray
    counts: np.ndarray
    factors: np.ndarray

    @property
    def shared(self) -> np.ndarray:
        """The covariate that all chains have at a place, or -1."""
        return np.where((self.owns == self.owns[0]).all(axis=0), self.owns[0], -1)

    def taken_up(self, image: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """``_beside``."""
        across = np.empty((-(-image.shape[0] // _SAMPLES), self.owns.shape[1], image.shape[1]))
        return launch(_beside, image, weights, self.covariates, self.shared, self.owns, self.counts, self.factors, across)


@compiled(nogil=True, error_model="numpy", fastmath={"contract"})
def _missed(along):
    """log(1 + e^-along) in eight lanes: how unlikely a label is, in nats, whose log odds are ``along``."""
    none = every(np.float32(0.0))
    return logarithm(exponential(none - size_of(along))) + larger(none - along, none)


@compiled(parallel=True, nogil=True, error_model="numpy", fastmath={"contract"})
def _ask(image, carried, steps, now, then, covariates, shared, owns, counts, said, weak, of, parts):
    """The log likelihood that the people of each chain have to gain by the ``image`` less the covariates' part ``steps``, which takes the image's place, while the covariates' coefficients go from ``now`` to ``then`` beside
    their best. ``parts`` [task, column] are the tasks' sums."""
    samples, columns = image.shape
    lanes, count, half = -(-columns // LANES) * LANES, owns.shape[1], np.float32(0.5)
    level, strength = np.zeros(lanes, dtype=np.float32), np.zeros(lanes, dtype=np.float32)
    for k in range(columns):
        level[k], strength[k] = weak[of[k]]
    for task in numba.prange(parts.shape[0]):
        first, values, part, line, aside, along = np.int64(task) * _SAMPLES, np.empty(columns), np.zeros(lanes, dtype=np.float32), np.empty(columns), np.empty(columns), np.empty(columns)
        sign, odds, moved = np.zeros(lanes, dtype=np.float32), np.zeros(lanes, dtype=np.float32), np.zeros(lanes, dtype=np.float32)
        for i in range(first, min(first + _SAMPLES, samples)):
            for k in range(columns):
                line[k], aside[k], along[k] = image[i, k], 0.0, 0.0
            for c in range(count):
                _look_up(values, covariates, i, c, shared, owns, counts)
                for k in range(columns):
                    line[k] -= values[k] * steps[c, k]
                    aside[k] += values[k] * now[c, k]
                    along[k] += values[k] * (then[c, k] - now[c, k])
            for k in range(columns):
                own, image[i, k], moved[k] = said[i, of[k]], line[k], line[k] + along[k]
                sign[k], odds[k] = own[0], (own[1] - carried[i, k]) * own[2] + aside[k]
            for at in range(0, lanes, LANES):
                way, here, by = read(sign, at), read(odds, at), read(moved, at)
                gain = _missed(way * here) - _missed(way * (here + by)) - read(strength, at) * way * way * by * (here - read(level, at) + half * by)
                write(part, at, read(part, at) + gain)
        for k in range(columns):
            parts[task, k] = part[k]


@compiled(parallel=True, nogil=True, error_model="numpy", fastmath={"contract"})
def _lean(image, towards, carried, steps, beside, covariates, shared, owns, counts, said, weak, of, slope):
    """``slope`` [people, chains]: that of the people's log likelihood over their weights where each chain's log odds have the image and the covariates' part of it (``steps``) ``towards`` 1 more, or -1 less, and the
    covariates' coefficients are ``beside`` their best."""
    samples, columns = image.shape
    lanes, count = -(-columns // LANES) * LANES, owns.shape[1]
    level, strength = np.zeros(lanes, dtype=np.float32), np.zeros(lanes, dtype=np.float32)
    for k in range(columns):
        level[k], strength[k] = weak[of[k]]
    for task in numba.prange(-(-samples // _SAMPLES)):
        first, values, there = np.int64(task) * _SAMPLES, np.empty(columns), np.empty(columns)
        sign, odds, over = np.zeros(lanes, dtype=np.float32), np.zeros(lanes, dtype=np.float32), np.zeros(lanes, dtype=np.float32)
        for i in range(first, min(first + _SAMPLES, samples)):
            for k in range(columns):
                there[k] = towards * np.float64(image[i, k])
            for c in range(count):
                _look_up(values, covariates, i, c, shared, owns, counts)
                for k in range(columns):
                    there[k] += values[k] * (beside[c, k] - towards * steps[c, k])
            for k in range(columns):
                own = said[i, of[k]]
                sign[k], odds[k], over[k] = own[0], (own[1] - carried[i, k]) * own[2] + there[k], own[2]
            for at in range(0, lanes, LANES):
                way, here, none, one = read(sign, at), read(odds, at), every(np.float32(0.0)), every(np.float32(1.0))
                fall = exponential(none - size_of(here))
                away = where(way * here, none, fall, one) / (one + fall)  # the chance of the label that the person doesn't have
                write(odds, at, (way * away - read(strength, at) * way * way * (here - read(level, at))) * read(over, at))
            for k in range(columns):
                slope[i, k] = odds[k]


def _led(image: np.ndarray, towards: float, steps: np.ndarray, carried: np.ndarray, weights: np.ndarray, adjusting: Adjusting, people: People) -> np.ndarray:
    """Where the covariates' coefficients go from their best by the written likelihood in one step up the people's own, in its metric [places, chains]. With few cases the constant has to give way by more than weights from
    elsewhere say as effects grow, or everybody's chances grow with them; and this goes by the effects alone."""
    launch(_lean, image, towards, carried, steps, np.zeros_like(steps), adjusting.covariates, adjusting.shared, adjusting.owns, adjusting.counts, people.said, people.weak, people.of, people.slope)
    return adjusting.taken_up(people.slope, weights)


def led_now(image: np.ndarray, carried: np.ndarray, weights: np.ndarray, adjusting: Adjusting, people: People) -> np.ndarray:
    """``People.led`` of chains as they stand. The ``image`` is 0."""
    return _led(image, 1.0, np.zeros((adjusting.owns.shape[1], image.shape[1])), carried, weights, adjusting, people)


@compiled(parallel=True, nogil=True, fastmath={"contract"})
def _onto(slope, weights, steps, covariates, shared, owns, counts, parts, sums):
    """W (slope - C ``steps``) takes the ``slope``'s place, and ``sums`` are the new columns'. ``parts`` [task, column] are the tasks' sums."""
    samples, columns = slope.shape
    count = owns.shape[1]
    for task in numba.prange(parts.shape[0]):
        first, part, line, values = np.int64(task) * _SAMPLES, parts[task], np.empty(columns), np.empty(columns)
        part[:] = 0.0
        for i in range(first, min(first + _SAMPLES, samples)):
            for k in range(columns):
                line[k] = slope[i, k]
            for c in range(count):
                _look_up(values, covariates, i, c, shared, owns, counts)
                for k in range(columns):
                    line[k] -= values[k] * steps[c, k]
            for k in range(columns):
                slope[i, k] = weights[i, k] * line[k]
                part[k] += slope[i, k]
    for k in range(columns):
        sums[k] = 0.0
        for task in range(parts.shape[0]):
            sums[k] += parts[task, k]


def slopes_there(genotypes: _Genotypes, signs: np.ndarray, beyond: np.ndarray | None, image: np.ndarray, carried: np.ndarray, weights: np.ndarray, adjusting: Adjusting, people: People) -> np.ndarray:
    """The products of a piece's records [records, models] with the slope of the ``people``'s log likelihood, the covariates' part taken out, where each chain's effects are ``beyond`` [models, members] less than they are, or
    where they are. The first place is the same wherever in the piece the chain is, for its other effects are in it as they are, and so is what of its covariates' coefficients doesn't go along (``People``). ``image`` [n,
    models] is 0 before and after, and the others are as for ``move_if``."""
    models, steps, beside = image.shape[1], np.zeros_like(people.beside), people.beside
    if beyond is not None:
        genotypes.codes.accumulate(row_sums(genotypes.record, signs, np.ascontiguousarray(beyond.astype(np.float64).T), genotypes.codes.place.shape[0]), image)
        steps = adjusting.taken_up(image, weights)
        beside = people.beside - people.led + _led(image, -1.0, steps, carried, weights, adjusting, people)
    given = adjusting.covariates, adjusting.shared, adjusting.owns, adjusting.counts
    launch(_lean, image, -1.0, carried, steps, beside, *given, people.said, people.weak, people.of, people.slope)
    sums = np.empty(models)
    launch(_onto, people.slope, weights, adjusting.taken_up(people.slope, weights), *given, np.empty((-(-image.shape[0] // _SAMPLES), models)), sums)
    if beyond is not None:
        image[:] = 0.0
    return genotypes.codes.back(people.slope, sums, np.float32)


@compiled(parallel=True, nogil=True, fastmath={"contract"})
def _go(image, carried, weights, taken):
    """carried -= W image in the columns that are ``taken``. The image is left 0."""
    samples, columns = image.shape
    for task in numba.prange(-(-samples // _SAMPLES)):
        first = np.int64(task) * _SAMPLES
        for i in range(first, min(first + _SAMPLES, samples)):
            for k in range(columns):
                carried[i, k] = carried[i, k] - weights[i, k] * image[i, k] if taken[k] else carried[i, k]
                image[i, k] = 0.0


def move_if(
    genotypes: _Genotypes, signs: np.ndarray, steps: np.ndarray, image: np.ndarray, carried: np.ndarray, weights: np.ndarray, adjusting: Adjusting, people: People, bar: np.ndarray,
) -> np.ndarray:
    """``move`` for chains of yes/no traits. A chain's steps are taken where its ``people`` gain more than the ``bar`` [chains] by them, in nats, and else all of them are left. The covariates' coefficients go along, in
    ``people`` too. Returns which chains took theirs."""
    genotypes.codes.accumulate(row_sums(genotypes.record, signs, np.ascontiguousarray(steps.T), genotypes.codes.place.shape[0]), image)
    parts, aside = np.empty((-(-image.shape[0] // _SAMPLES), image.shape[1])), adjusting.taken_up(image, weights)
    led = _led(image, 1.0, aside, carried, weights, adjusting, people)
    beside = people.beside - people.led + led
    launch(_ask, image, carried, aside, people.beside, beside, adjusting.covariates, adjusting.shared, adjusting.owns, adjusting.counts, people.said, people.weak, people.of, parts)
    # A gain that isn't a number takes nothing.
    taken = parts.sum(axis=0) > bar
    launch(_go, image, carried, weights, taken)
    people.beside[:, taken], people.led[:, taken] = beside[:, taken], led[:, taken]
    return taken
