"""A hundred yes/no traits' chains side by side, each told at every record what its relatives' effects are at that moment. The page is benchmarks/results/shared_effects.

    python -m benchmarks.prior_study.chains_together --cohort COHORT --parts PARTS --scenarios share_50 --seeds 0 1 2

PARTS holds what ``shared_effects part`` wrote for the same scenarios and seeds; the finished scores of this arm go to PARTS/chains_private, with ``--private 0`` to PARTS/chains, and ``shared_effects join`` puts them beside the others.

``related_traits`` adds up finished effects. Each trait has shrunk its own before, and what is too weak in every single one stays lost. Here nothing is finished: with the traits in order, the most
informative first, trait t's effects are

    b_t = c_t + private_t,    c_t = sum_{e < t} a_te c_e + own_t,

own_t and private_t being sparse with the law of a trait on its own, only rarer: the relatives take over a part of its expected variance, and the sum stays what it was. Only c_t can be in other traits too. Without
private effects (``--private 0``) everything that the first trait of a family has is expected in all others, what it has for itself as well, and it is pulled down. An effect that no relative has a part in is own
or private with the odds of ``PRIVATE``, whichever fits better what the others' data say about it. So b = W own + private with W = (1 - A)^-1. All own and private effects are drawn one record after the other
from all traits' data together, and after every sweep the relations a_te from all records of the genome together. A relation is 0 or, with a probability that is learned, normal
around a learned middle with a learned spread; all three are drawn too. Where nothing is related, A is 0 and every trait has its own chain.

What the number of a trait's own effects says about its relations is left out: the part they leave to it follows from them alone."""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numba
import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.prior_study.related_diseases import HERITABILITY, odds_per_liability, scored
from benchmarks.prior_study.shared_effects import SCENARIOS, SHARE, families, simulated
from benchmarks.prior_study.shared_places import ACTIVE, Region

SWEEPS, BURN = 400, 200
PRIVATE = 0.5
"""Of the chance of an effect that no relative explains: that it is only this trait's. Even, for nothing is known beforehand about which of the two it is."""
NEAR = 64
"""Records that are read at a time."""
LEAST_OWN = 1e-3
"""Of a trait's expected variance: relations that would explain more are not possible."""


@numba.njit(parallel=True, cache=True, fastmath={"reassoc", "contract"})
def _swept(gram, score, turn, across, whole, effect, field, often, active, variance, total, seed):
    """One sweep over every copy. ``score`` [copies, traits, records] is the data; ``turn`` x score is what they say about every trait's own and private effects, ``across`` how much two of these overlap, and ``whole``
    [traits, effects] makes the traits' effects from them.
    ``effect`` holds the own effects and ``field`` = effect x gram. Adds the conditional means of the effects to ``total``, and gives effect'G effect and effect'score over all copies.

    An effect goes from own to private and back in one step as well: to be given up in one place and found again in the other, a clear one would have to be missing in between, which hardly ever happens.
    ``NEAR`` records at a time are turned, so that all that one record needs lies together."""
    copies, effects, records = effect.shape
    traits = score.shape[1]
    overlap, met = np.zeros((copies, effects, effects), np.float32), np.zeros((copies, effects, traits), np.float32)
    for copy in numba.prange(copies):
        np.random.seed(seed + copy)
        said, expected = np.dot(turn, score[copy]), np.empty((effects, records), np.float32)
        fields, heard = np.empty((NEAR, effects), np.float32), np.empty((NEAR, effects), np.float32)
        held, means = np.empty((NEAR, effects), np.float32), np.empty((NEAR, effects), np.float32)
        for first in range(0, records, NEAR):
            count = min(NEAR, records - first)
            for e in range(effects):
                for k in range(count):
                    fields[k, e], heard[k, e], held[k, e] = field[copy, e, first + k], said[e, first + k], effect[copy, e, first + k]
            for k in range(count):
                j, here = first + k, fields[k]
                row, own = gram[j], gram[j, j]
                for e in range(effects):
                    explained = np.float32(0.0)
                    for other in range(effects):
                        explained += across[e, other] * here[other]
                    precision = across[e, e] * own
                    slope = heard[k, e] - explained + precision * held[k, e]
                    shrunk = variance[j] / (1.0 + variance[j] * precision)
                    value, chance = slope * shrunk, often[e] * active[j]
                    odds = chance / (1.0 - chance) * np.sqrt(shrunk / variance[j]) * np.exp(min(0.5 * slope * value, 80.0))
                    chance = odds / (1.0 + odds)
                    means[k, e] = chance * value
                    drawn = np.float32(value + np.sqrt(shrunk) * np.random.standard_normal()) if np.random.random() < chance else np.float32(0.0)
                    _moved(field[copy, e], fields, e, k, count, first, row, drawn - held[k, e])
                    held[k, e] = drawn
                for t in range(effects - traits):
                    if (held[k, t] != 0.0) != (held[k, traits + t] != 0.0):
                        at, there = (t, traits + t) if held[k, t] != 0.0 else (traits + t, t)
                        size, ahead = held[k, at], heard[k, there] - heard[k, at]
                        for other in range(effects):
                            ahead -= (across[there, other] - across[at, other]) * here[other]
                        gain = size * ahead - 0.5 * size * size * own * (across[there, there] + across[at, at] - 2.0 * across[there, at])
                        before, after = often[at] * active[j], often[there] * active[j]
                        if np.random.random() * before * (1.0 - after) < np.exp(min(gain, 80.0)) * after * (1.0 - before):
                            _moved(field[copy, at], fields, at, k, count, first, row, -size)
                            _moved(field[copy, there], fields, there, k, count, first, row, size)
                            held[k, at], held[k, there] = np.float32(0.0), size
            for e in range(effects):
                for k in range(count):
                    effect[copy, e, first + k], expected[e, first + k] = held[k, e], means[k, e]
        total[copy] += np.dot(whole, expected)
        overlap[copy], met[copy] = np.dot(effect[copy], field[copy].T), np.dot(effect[copy], score[copy].T)
    return overlap, met


@numba.njit(cache=True, fastmath={"reassoc", "contract"})
def _moved(field, fields, e, k, count, first, row, step):
    """The ``field`` of effect e after record first + k has moved by ``step``, and its part in ``fields``."""
    if step != 0.0:
        for i in range(len(field)):
            field[i] += step * row[i]
        for i in range(k, count):
            fields[i, e] += step * row[first + i]


@numba.njit(cache=True)
def _related(weight, whole, overlap, met, precision, reach, private, often, centre, square, seed):
    """Draws the relations ``weight`` [traits, traits] in place, one trait after the other, with the own effects held; ``whole`` = (1 - weight)^-1 follows. ``overlap`` = own'G own and ``met`` = own'(score - the private effects' part); ``precision`` is that of
    the traits' chance errors, and an effect moves trait t's score by ``reach`` [t]. Gives the number of relations, their sum and that of their squares.

    Relatives never explain more of a trait's expected variance than there is: a draw that would is not taken. Where new relations among the relatives have made it so, the trait's are made smaller first."""
    np.random.seed(seed)
    traits = len(reach)
    between, said = whole @ overlap @ whole.T, whole @ met  # b'G b and b'score
    shrunk, base = np.empty(traits), np.log(often / (1.0 - often)) - 0.5 * centre**2 / square
    count, total, squares = 0, 0.0, 0.0
    likeness = np.zeros((traits, traits))  # the covariance of what traits can share, where a trait's whole variance is 1
    likeness[0, 0] = 1.0 - private
    for t in range(1, traits):
        down = whole[:, t].copy()
        reading = precision @ (reach * down)
        information = np.sum(reach * down * reading)
        left = np.empty(t)
        for e in range(t):
            left[e] = np.sum((said[e] - reach * between[e]) * reading)
        change, near = np.zeros(traits), np.zeros(t)
        for e in range(t):
            for other in range(t):
                near[e] += likeness[e, other] * weight[t, other]
        explained = np.sum(near * weight[t, :t])
        if explained > 1.0 - LEAST_OWN:
            smaller = np.sqrt((1.0 - LEAST_OWN) / explained)
            change[:t] = (smaller - 1.0) * weight[t, :t]
            for e in range(t):
                for other in range(t):
                    left[e] -= information * between[e, other] * change[other]
            weight[t, :t] *= smaller
            near *= smaller
            explained = 1.0 - LEAST_OWN
        for e in range(t):
            shrunk[e] = square / (1.0 + square * information * between[e, e])
            slope = left[e] + information * between[e, e] * weight[t, e] + centre / square
            value = slope * shrunk[e]
            chance = 1.0 / (1.0 + np.exp(min(-(base + 0.5 * np.log(shrunk[e] / square) + 0.5 * slope * value), 700.0)))
            drawn = value + np.sqrt(shrunk[e]) * np.random.standard_normal() if np.random.random() < chance else 0.0
            step = drawn - weight[t, e]
            more = explained + step * (2.0 * near[e] + step * likeness[e, e])
            if step != 0.0 and more <= 1.0 - LEAST_OWN:
                for other in range(t):
                    left[other] -= step * information * between[e, other]
                    near[other] += step * likeness[e, other]
                change[e], weight[t, e], explained = change[e] + step, drawn, more
        likeness[t, :t] = near
        likeness[:t, t] = near
        likeness[t, t] = explained + (1.0 - explained) * (1.0 - private)
        for e in range(t):
            if weight[t, e] != 0.0:
                count, total, squares = count + 1, total + weight[t, e], squares + weight[t, e] ** 2
        if np.any(change):
            # b_u gains down_u x (change'b) for t and everybody who follows from t.
            whole += np.outer(down, change @ whole)
            said += np.outer(down, change @ said)
            along = between @ change
            between += np.outer(down, along) + np.outer(along, down) + np.outer(down, down) * (change @ along)
    return count, total, squares


def left_to_own(weight: np.ndarray, private: float) -> np.ndarray:
    """The part of every trait's expected variance that its relatives don't explain, where every trait's is 1 in all and ``private`` of that part can't be shared."""
    traits = len(weight)
    own, likeness = np.ones(traits), np.zeros((traits, traits))
    for t in range(traits):
        likeness[t, :t] = likeness[:t, t] = weight[t, :t] @ likeness[:t, :t]
        explained = weight[t, :t] @ likeness[:t, t]
        own[t] = max(1.0 - explained, LEAST_OWN)
        likeness[t, t] = explained + own[t] * (1.0 - private)
    return own


@dataclass(frozen=True)
class Found:
    halves: np.ndarray
    """The effects' means [2, copies, traits, records] on the liability, from each half of the sweeps."""
    weight: np.ndarray
    """The relations' means [traits, traits], both in the order of the data."""


def together(gram: np.ndarray, score: np.ndarray, errors: np.ndarray, reach: np.ndarray, active: np.ndarray, variance: np.ndarray, seed: int, sweeps: int = SWEEPS, burn: int = BURN,
             given: np.ndarray | None = None, private: float = PRIVATE) -> Found:
    """From ``score`` [copies, traits, records] = gram x effects x ``reach`` [traits] plus chance errors of covariance gram x ``errors``. A trait on its own has an effect at a record with the probability
    ``active`` [records], then N(0, ``variance`` [records]). ``given``: relations [traits, traits] that are known, each trait's on those before it, and not learned."""
    order = np.arange(len(reach)) if given is not None else np.argsort(-reach * reach / np.diag(errors), kind="stable")
    score, reach, precision = np.ascontiguousarray(score[:, order], dtype=np.float32), reach[order], np.linalg.inv(errors[np.ix_(order, order)])
    traits, rng = len(reach), np.random.default_rng(seed)
    weight = np.zeros((traits, traits)) if given is None else given.copy()
    pairs, began, mean = traits * (traits - 1) // 2, time.time(), np.zeros((traits, traits))
    alone, parts = np.eye(traits)[:, : traits if private else 0], np.repeat([1.0 - private, private], traits)[: 2 * traits if private else traits]
    drawn = (len(score), len(parts), score.shape[2])
    effect, field, before, halves = (np.zeros(shape, np.float32) for shape in (drawn, drawn, score.shape, (2, *score.shape)))
    # As in ``related_traits``: before the data each trait has about one relative, with a weight of .5.
    often, centre, square = 1.0 / traits, 0.0, 0.25
    with threadpool_limits(1, user_api="blas"):
        for sweep in range(-burn, sweeps):
            whole = np.linalg.inv(np.eye(traits) - weight)
            made = np.hstack([whole, alone])
            reading = (made.T * reach) @ precision
            across, own = reading @ (reach[:, None] * made), left_to_own(weight, private)
            overlap, met = _swept(gram, score, reading.astype(np.float32), across.astype(np.float32), made.astype(np.float32), effect, field, np.resize(own, len(parts)) * parts, active, variance,
                                  before if sweep < 0 else halves[2 * sweep // sweeps], seed + 1 + (sweep + burn) * len(score))
            if given is None:
                overlap, met = overlap[:, :traits].sum(axis=0, dtype=np.float64), met[:, :traits].sum(axis=0, dtype=np.float64)
                count, total, squares = _related(weight, whole, overlap[:, :traits].copy(), met - overlap[:, traits:] @ alone.T * reach, precision, reach, private, often, centre, square,
                                                 int(rng.integers(2**31)))
                often = float(np.clip(rng.beta(1.0 + count, traits - 1.0 + pairs - count), 1e-12, 1.0 - 1e-12))
                square = 0.5 * (0.25 + squares - total**2 / (1.0 + count)) / rng.gamma(0.5 * (1.0 + count))
                centre = total / (1.0 + count) + np.sqrt(square / (1.0 + count)) * rng.standard_normal()
            if sweep >= 0:
                mean += weight / sweeps
            if (sweep + burn) % 50 == 49:
                print(f"sweep {sweep + 1}: {np.count_nonzero(weight)} relations of {pairs}, often {often:.4f}, middle {centre:+.3f}, spread {np.sqrt(square):.3f}, own part {own.min():.2f} to {own.max():.2f}, {time.time() - began:.0f} s", flush=True)
    back = np.argsort(order)
    return Found(halves[:, :, back] / (0.5 * sweeps), mean[np.ix_(back, back)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--parts", type=Path, required=True)
    parser.add_argument("--scenarios", nargs="+", choices=tuple(SCENARIOS), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--private", type=float, default=PRIVATE)
    parser.add_argument("--sweeps", type=int, default=SWEEPS)
    parser.add_argument("--burn", type=int, default=BURN)
    given = parser.parse_args()
    began, region = time.time(), Region(given.cohort)
    curvature, slope, out = SHARE * (1.0 - SHARE), odds_per_liability(SHARE), given.parts / ("chains_private" if given.private else "chains")
    out.mkdir(parents=True, exist_ok=True)
    for name in given.scenarios:
        studies = [simulated(region, name, seed) for seed in given.seeds]
        score, errors = np.concatenate([study.score.transpose(0, 2, 1).astype(np.float32) for study in studies]), np.mean([study.errors for study in studies], axis=0)
        print(f"{name}: {len(studies)} parts made, {time.time() - began:.0f} s", flush=True)
        found = together(region.gram, score, errors, curvature * slope, ACTIVE * region.share, HERITABILITY * region.variance, 11, given.sweeps, given.burn, private=given.private)
        print(f"{name}: chains done, {time.time() - began:.0f} s", flush=True)
        related = np.tril(np.equal.outer(families(name), families(name)) & (SCENARIOS[name][0] > 0.0), -1)
        others = np.tril(~related, -1)
        print(f"{name}: mean relation of relatives {found.weight[related].mean() if related.any() else 0.0:.3f}, root mean square of the others {np.sqrt(np.mean(np.square(found.weight[others]))):.4f}", flush=True)
        copies = len(score) // len(studies)
        for at, (seed, study) in enumerate(zip(given.seeds, studies)):
            first, second = found.halves[:, at * copies : (at + 1) * copies]
            np.savez(out / f"{name}_{seed}.npz", weight=found.weight, **scored(region, study, {"chains": 0.5 * (first + second), "chains_first_half": first, "chains_second_half": second}))
        print(f"{name}: scored, {time.time() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
