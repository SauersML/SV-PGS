"""What the laws of many traits say about the law of each: a middle and a spread for every number, learned from the other traits.

    python -m benchmarks.averages.join_laws OUT.json LAW.npz... [--form crowd_or_odd] [--without trait]

LAW.npz are laws that ``learn_law`` wrote, TRAIT.START.npz, of traits on the same records: a column is centred on the records, so on others the share that acts means something else. Columns are matched by
name, and a trait without one says nothing about it. Each law keeps its trait's own log evidence about its numbers, -1/2 x'Mx + b'x. OUT.json goes to ``learn_law --known``, best
with ``--first`` and a few more rounds, for a quadratic holds only near the numbers where it was taken.

A trait follows the crowd or is odd. In the crowd each of its numbers is normal around a middle, with a spread, that all share; an odd trait has the wide prior of a trait on its own. That is so for the shape
(the share of records that act and the width) and for the columns separately: a trait can have few large effects and ordinary annotations. Middles, spreads and the share of odd traits are drawn, never set to a best
value: with few traits the best spread is often 0, and that would say that all traits are the same. How much a trait's effects explain is its own affair.

A trait's prior comes from a chain that hasn't seen it, so its evidence counts once. Only which of the two it is, crowd or odd, takes its own evidence too, and the prior is then the normal law with the mixture's mean
and variance. ``--form normal`` has no odd traits. ``--without kind`` leaves out all traits of its kind (the name up to the last _): what a new trait would be told by a crowd of other kinds."""
from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sv_pgs.effect_law import ACTING, MATTERS, PRIOR_SPREAD, TRAIT, WIDTHS


SHAPE, OWN = [0, 2], [1, 3]
"""The numbers of ``TRAIT`` that traits share, and those that stay each trait's own."""
SWEEPS, BURN = 1500, 300


@dataclass(frozen=True)
class Traits:
    """Every trait's log evidence -1/2 x'Mx + b'x about the numbers that traits share, first those of the shape, then the columns'."""

    matrix: np.ndarray
    linear: np.ndarray

    @classmethod
    def of(cls, matrix: np.ndarray, linear: np.ndarray, error: np.ndarray, numbers: np.ndarray) -> Traits:
        """From ``learn_law``'s. Its b has a sampling error of covariance ``error``, so at the true numbers x it is N(Mx, M + ``error``), and the evidence is flatter than M says; otherwise that noise would
        look like a difference between traits. A trait's own numbers are integrated out, with their wide prior around where it found them."""
        seen = matrix @ np.linalg.pinv(matrix + error, hermitian=True)
        matrix, linear = seen @ matrix, np.einsum("tij,tj->ti", seen, linear)
        shared = np.setdiff1d(np.arange(linear.shape[1]), OWN)
        precision = np.diag(PRIOR_SPREAD[OWN] ** -2.0)
        across = matrix[:, shared][:, :, OWN]
        weight = across @ np.linalg.inv(matrix[:, OWN][:, :, OWN] + precision)
        return cls(matrix[:, shared][:, :, shared] - weight @ across.transpose(0, 2, 1), linear[:, shared] - np.einsum("tij,tj->ti", weight, linear[:, OWN] + numbers[:, OWN] @ precision))

    @classmethod
    def named(cls, laws: Sequence[Mapping[str, np.ndarray]]) -> tuple[list[str], Traits]:
        """All columns that the laws have, and the traits' evidence about them, with zeros where a trait has no such column."""
        columns = list(dict.fromkeys(str(name) for law in laws for name in law["names"]))
        size = len(SHAPE) + 2 * len(columns)
        matrix, linear = np.zeros((len(laws), size, size)), np.zeros((len(laws), size))
        for trait, law in enumerate(laws):
            one, at = cls.of(*(law[key][None] for key in ("matrix", "linear", "linear_error", "numbers"))), len(SHAPE) + np.array([columns.index(str(name)) for name in law["names"]])
            places = np.concatenate([np.arange(len(SHAPE)), at, at + len(columns)])
            matrix[trait][np.ix_(places, places)], linear[trait, places] = one.matrix[0], one.linear[0]
        return columns, cls(matrix, linear)


@dataclass(frozen=True)
class Alone:
    """The prior of a trait on its own, by number, and that of the crowd's middle; the spread's is half-normal of the same width."""

    middle: np.ndarray
    spread: np.ndarray

    @classmethod
    def of(cls, columns: int) -> Alone:
        return cls(np.concatenate([[np.log(ACTING / (1.0 - ACTING)), 0.0], np.zeros(2 * columns)]), np.concatenate([PRIOR_SPREAD[SHAPE], np.ones(2 * columns)]))


def _under(traits: Traits, middle: np.ndarray, spread: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """With the prior N(``middle``, ``spread``^2) [priors, numbers]: every trait's log evidence, and its numbers' means and the root of their covariance [traits, priors, ...]."""
    precision = spread**-2.0
    root = np.linalg.cholesky(traits.matrix[:, None] + np.eye(middle.shape[1]) * precision[:, None])
    back = np.linalg.inv(root)
    half = np.einsum("tpij,tpj->tpi", back, traits.linear[:, None] + middle * precision)
    evidence = 0.5 * np.square(half).sum(axis=2) - np.log(np.einsum("tpii->tpi", root)).sum(axis=2) - (np.log(spread) + 0.5 * np.square(middle / spread)).sum(axis=1)
    return evidence, np.einsum("tpji,tpj->tpi", back, half), back


@dataclass(frozen=True)
class Crowd:
    middles: np.ndarray
    spreads: np.ndarray
    """[draws, numbers]"""
    odd: np.ndarray
    """[draws, 2]: the share of odd traits, in their shape and in their columns."""


def crowd(traits: Traits, alone: Alone, odd: bool, seed: int, sweeps: int = SWEEPS, burn: int = BURN) -> Crowd:
    """A Gibbs chain over the middles, the spreads, the share of odd traits, who is odd and every trait's numbers."""
    rng, size = np.random.default_rng(seed), alone.middle.size
    shape, says = np.arange(size) < len(SHAPE), np.einsum("tii->ti", traits.matrix) > 0.0
    middle, spread, share = alone.middle.copy(), 0.5 * alone.spread, np.full(2, 0.2 if odd else 0.0)
    widths, draws = WIDTHS[1:, None] * alone.spread, ([], [], [])
    for sweep in range(-burn, sweeps):
        evidence, means, back = _under(traits, *_priors(middle, spread, alone, odd))
        chance = evidence + _logs(share, odd)
        chosen = np.argmax(chance + rng.gumbel(size=chance.shape), axis=1)
        at = np.arange(len(chosen))
        numbers = means[at, chosen] + np.einsum("tji,tj->ti", back[at, chosen], rng.standard_normal((len(chosen), size)))
        apart = np.stack([chosen // 2, chosen % 2], axis=1) > 0
        inside = says & ~np.where(shape, apart[:, :1], apart[:, 1:])
        count, total = inside.sum(axis=0), np.where(inside, numbers, 0.0).sum(axis=0)
        precision = count / spread**2 + alone.spread**-2.0
        middle = (total / spread**2 + alone.middle * alone.spread**-2.0) / precision + rng.standard_normal(size) / np.sqrt(precision)
        square = np.where(inside, np.square(numbers - middle), 0.0).sum(axis=0)
        log = np.log(MATTERS)[:, None] - count * np.log(widths) - 0.5 * square / widths**2
        spread = widths[np.argmax(log + rng.gumbel(size=log.shape), axis=0), np.arange(size)]
        if odd:
            share = np.clip(rng.beta(1 + apart.sum(axis=0), 1 + (~apart).sum(axis=0)), 1e-9, 1.0 - 1e-9)
        if sweep >= 0:
            for kept, value in zip(draws, (middle, spread, share)):
                kept.append(value)
    return Crowd(*map(np.array, draws))


def _priors(middle: np.ndarray, spread: np.ndarray, alone: Alone, odd: bool) -> tuple[np.ndarray, np.ndarray]:
    """[1 or 4, numbers]: crowd in both; and with odd traits also odd columns, odd shape, both."""
    shape, kinds = np.arange(middle.size) < len(SHAPE), [(0, 0), (0, 1), (1, 0), (1, 1)] if odd else [(0, 0)]
    apart = np.array([np.where(shape, first, second) for first, second in kinds]) > 0
    return np.where(apart, alone.middle, middle), np.where(apart, alone.spread, spread)


def _logs(share: np.ndarray, odd: bool) -> np.ndarray:
    """The log of the chances of what ``_priors`` lists."""
    if not odd:
        return np.zeros(1)
    first, second = np.log(np.stack([1.0 - share, share], axis=1))
    return np.add.outer(first, second).ravel()


def told(traits: Traits, at: int, found: Crowd, alone: Alone, odd: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What trait ``at`` is told by a crowd that hasn't seen it: every number's middle and spread, and its own chances to be odd in the shape and in the columns."""
    one, shape = Traits(traits.matrix[[at]], traits.linear[[at]]), np.arange(alone.middle.size) < len(SHAPE)
    logs = np.array([_under(one, *_priors(middle, spread, alone, odd))[0][0] + _logs(share, odd) for middle, spread, share in zip(found.middles, found.spreads, found.odd)])
    chance = np.exp(logs - logs.max()).sum(axis=0)
    chance = (chance / chance.sum()).reshape((2, 2) if odd else (1, 1))
    apart = np.array([chance[1:].sum(), chance[:, 1:].sum()])
    weight, middle = np.where(shape, *apart), found.middles.mean(axis=0)
    mean = (1.0 - weight) * middle + weight * alone.middle
    square = (1.0 - weight) * (np.square(found.spreads).mean(axis=0) + found.middles.var(axis=0) + middle**2) + weight * (alone.spread**2 + alone.middle**2)
    return mean, np.sqrt(square - mean**2), apart


def named(middle: np.ndarray, spread: np.ndarray, columns: list[str]) -> dict[str, object]:
    """As ``learn_law --known`` reads it."""
    pairs, count = np.stack([middle, spread], axis=1).round(5).tolist(), len(SHAPE)
    return {TRAIT[number]: pairs[at] for at, number in enumerate(SHAPE)} | {
        name: {"odds": pairs[count + at], "variance": pairs[count + len(columns) + at]} for at, name in enumerate(columns)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("laws", type=Path, nargs="+")
    parser.add_argument("--form", choices=("crowd_or_odd", "normal"), default="crowd_or_odd")
    parser.add_argument("--without", choices=("trait", "kind"), default="trait")
    given = parser.parse_args()
    names, laws = [path.name.split(".")[0] for path in given.laws], [np.load(path) for path in given.laws]
    if len(set(names)) < len(names):
        raise ValueError("every trait has to be there once")
    (columns, traits), odd = Traits.named(laws), given.form == "crowd_or_odd"
    alone = Alone.of(len(columns))
    kinds = np.array(names if given.without == "trait" else [name.rpartition("_")[0] for name in names])

    def chain(left_out: str) -> Crowd:
        kept = kinds != left_out
        return crowd(Traits(traits.matrix[kept], traits.linear[kept]), alone, odd, 11)

    with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        everybody, *others = pool.map(chain, ["", *np.unique(kinds)])
    of_kind, known = dict(zip(np.unique(kinds), others)), {}
    for number, name in enumerate([*(TRAIT[at] for at in SHAPE), *(f"{name}, {what}" for what in ("odds", "variance") for name in columns)]):
        middle, spread = everybody.middles[:, number], everybody.spreads[:, number]
        print("CROWD", name, json.dumps({"middle": round(float(middle.mean()), 3), "error": round(float(middle.std()), 3), "spread": np.quantile(spread, [0.5, 0.05, 0.95]).round(2).tolist()}), flush=True)
    print("ODD", json.dumps({"shape": np.quantile(everybody.odd[:, 0], [0.5, 0.05, 0.95]).round(2).tolist(), "columns": np.quantile(everybody.odd[:, 1], [0.5, 0.05, 0.95]).round(2).tolist()}), flush=True)
    for at, (name, kind) in enumerate(zip(names, kinds)):
        middle, spread, apart = told(traits, at, of_kind[kind], alone, odd)
        known[name] = {number: prior for number, prior in named(middle, spread, columns).items() if number in TRAIT or number in laws[at]["names"]}
        print("TOLD", name, json.dumps({"odd in shape, columns": apart.round(3).tolist(), "log odds of acting": [round(float(middle[0]), 2), round(float(spread[0]), 2)]}), flush=True)
    given.out.write_text(json.dumps(known))


if __name__ == "__main__":
    main()
