"""Can one table serve traits whose people differ, if rare records are drawn by themselves?

A piece's common records are drawn by everybody's correlations, forwards and backwards in turn, about a place that doesn't depend on where the chain is, and the whole step is taken or refused by the
people's exact likelihood (Liu 2001, the surrogate transition method). With rare records in it that step is refused too often: their few carriers are far from the parabola that a table stands for. So records whose
carriers' weights add up to less than ``few`` are drawn one at a time from their carriers' likelihood, all others where they are now. That needs no table and no decision for a group.

The traits: yes/no ones with 1 % cases, and measured ones that people lack, a fifth by chance or all of the larger ancestry. A measured trait's likelihood is a parabola, so all its records go by the table. Effects are small or, one in a
hundred, wide. The first piece has a pair: 35 people carry a record without an effect, and one in seven of them another one with a large effect. In the third piece half of the records have 5 to 20 carriers.

One line a case and way: how often a step is taken by each group of pieces, and by the group and chain that took the fewest; the deviation of the log of the ratio that decides it, by group; how far the scores' means are from
the first line's over their deviation, for all people and for those who carry one of the pair; and the scores' variance over the first line's. The first line's own distances are what two such runs would differ by. The case ``small``
begins with every record drawn singly by everybody's likelihood, which has no table, no parabola and no step of a group.

    python -m benchmarks.averages.guided_split"""
from __future__ import annotations

import argparse
import itertools
import time
from typing import NamedTuple

import numba
import numpy as np
from scipy.special import expit

PASSES = 10
STEEP, FLAT = 0.98, 0.90
"""How much of a haplotype's latent value the next record keeps, in the two ancestries."""
OFTEN = 0.01
"""How often an effect is wide."""
RARE = 0.02
"""The highest frequency of a rare record in its ancestry."""


@numba.njit
def _told(step, size, before):
    """What a record's carriers say of a ``step`` of its effect beyond a straight line, with the slope and curvature: ``before`` are their chances where they are now."""
    value = slope = curvature = 0.0
    for one in range(size.shape[0]):
        away, chance = size[one] * step, before[one]
        if away > 30.0:  # exp(-away) is nothing here, and exp(away) would soon be too much
            whole, after = np.log(chance) + away, 1.0
        else:
            growth = np.expm1(away)
            inside = 1.0 + chance * growth
            whole, after = np.log(inside), chance * (1.0 + growth) / inside
        value += away * chance - whole
        slope += size[one] * (chance - after)
        curvature -= size[one] ** 2 * after * (1.0 - after)
    return value, slope, curvature


@numba.njit
def _both(first, second):
    return max(first, second) + np.log1p(np.exp(-abs(first - second)))


@numba.njit(parallel=True)
def _singly(odds, effects, cases, records, begins, who, size, inverse, share, seeds):
    """Draws each chain's effects of the ``records`` one after the other, each from its likelihood by the people ``who`` carry it with all others where they are, and moves these people's ``odds`` [chain][person]. The draw is one
    of Metropolis and Hastings: offered from two normal densities, one for each part of the prior, which depend on the others alone."""
    for chain in numba.prange(effects.shape[0]):
        np.random.seed(seeds[chain])
        middle, precision, mass = np.empty(2), np.empty(2), np.empty(2)
        for number in range(records.shape[0]):
            record, here = records[number], slice(begins[number], begins[number + 1])
            people, sizes = who[here], size[here]
            before, line, longest = np.empty(sizes.shape[0]), 0.0, 0.0
            for one in range(sizes.shape[0]):
                before[one] = 1.0 / (1.0 + np.exp(-odds[chain, people[one]]))
                line += sizes[one] * (cases[people[one]] - before[one])
                longest = max(longest, abs(sizes[one]))
            now = effects[chain, record]
            for part in range(2):
                tight, at = inverse[record, part], -now  # from an effect of 0, whatever it is now
                for _turn in range(40):
                    _value, slope, curvature = _told(at, sizes, before)
                    sharp = tight - curvature
                    step = min(max((line + slope - tight * (now + at)) / sharp, -1.0 / longest), 1.0 / longest)
                    at += step
                    if step * step * sharp < 1e-6:
                        break
                value, _slope, curvature = _told(at, sizes, before)
                middle[part], precision[part] = at, tight - curvature
                mass[part] = np.log(share[record, part]) + 0.5 * np.log(tight / precision[part]) + line * at + value - 0.5 * tight * (now + at) ** 2
            wide = 1.0 / (1.0 + np.exp(mass[0] - mass[1]))
            precision *= 0.5  # wider than the density at its peak, since a likelihood falls more slowly on one side
            part = 1 if np.random.random() < wide else 0
            new = middle[part] + np.random.normal() / np.sqrt(precision[part])
            worth = np.empty(2)
            for one in range(2):
                step = new if one else 0.0
                prior, offered = np.empty(2), np.empty(2)
                for which in range(2):
                    tight, chosen = inverse[record, which], wide if which else 1.0 - wide
                    prior[which] = np.log(share[record, which]) + 0.5 * np.log(tight) - 0.5 * tight * (now + step) ** 2
                    offered[which] = np.log(chosen + 1e-300) + 0.5 * np.log(precision[which]) - 0.5 * precision[which] * (step - middle[which]) ** 2
                worth[one] = line * step + _told(step, sizes, before)[0] + _both(prior[0], prior[1]) - _both(offered[0], offered[1])
            if np.log(np.random.random()) < worth[1] - worth[0]:
                effects[chain, record] += new
                for one in range(sizes.shape[0]):
                    odds[chain, people[one]] += sizes[one] * new


@numba.njit(parallel=True)
def _passes(table, pull, start, centre, inverse, share, seeds):
    """Each chain's effects [chain][record] after ``PASSES`` over a piece, forwards and backwards in turn, and what the density that the ``table`` stands for gains by it, without the prior."""
    chains, records = start.shape
    found, gain = start.copy(), np.empty(chains)
    for chain in numba.prange(chains):
        np.random.seed(seeds[chain])
        own, middle, mass = found[chain], centre[chain], np.empty(2)
        slope = pull[chain] - table @ (own - middle)
        before = 0.5 * np.dot(own - middle, pull[chain] + slope)
        for turn in range(PASSES):
            for place in range(records):
                record = place if turn % 2 == 0 else records - 1 - place
                square = table[record, record]
                line = slope[record] + square * own[record]
                for part in range(2):
                    tight = inverse[record, part]
                    mass[part] = np.log(share[record, part]) + 0.5 * np.log(tight / (square + tight)) + 0.5 * line * line / (square + tight)
                part = 1 if np.random.random() < 1.0 / (1.0 + np.exp(mass[0] - mass[1])) else 0
                precision = square + inverse[record, part]
                step = line / precision + np.random.normal() / np.sqrt(precision) - own[record]
                own[record] += step
                slope -= table[record] * step
        gain[chain] = 0.5 * np.dot(own - middle, pull[chain] + slope) - before
    return found, gain


class People(NamedTuple):
    """Genotypes [person][record] of independent pieces of ``width`` records over their deviations ``scales``: less their mean, but as they are for the ``rare`` ones, so that who carries none has 0. ``second``: who has the second
    ancestry, with other frequencies and correlations that reach less far."""

    values: np.ndarray
    scales: np.ndarray
    rare: np.ndarray
    second: np.ndarray
    width: int
    pair: tuple[int, int]

    @classmethod
    def made(cls, rng: np.random.Generator, people: int, pieces: int, width: int) -> People:
        second = rng.random(people) < 0.3
        values, rare, sizes = np.empty((people, pieces * width), dtype=np.float32), np.zeros(pieces * width, dtype=bool), np.array([people - second.sum(), second.sum()])
        for piece in range(pieces):
            common = rng.uniform(0.02, 0.5, width)
            chance = np.stack([common, np.clip(rng.beta(common * 9.0, (1.0 - common) * 9.0), 0.02, 0.98)])
            few = np.flatnonzero(rng.random(width) < (0.5 if piece == 2 else 0.3))
            there = rng.integers(0, 2, few.size)
            chance[:, few], rare[piece * width + few] = 0.0, True
            chance[there, few] = rng.uniform(5.0, 20.0, few.size) / (2.0 * sizes[there]) if piece == 2 else np.exp(rng.uniform(np.log(9.0 / people), np.log(RARE), few.size))
            levels, keep = np.quantile(rng.standard_normal(1_000_001), 1.0 - chance), np.where(second, FLAT, STEEP)
            latent = rng.standard_normal((2, people))
            for record in range(width):
                latent = keep * latent + np.sqrt(1.0 - keep**2) * rng.standard_normal((2, people))
                column = (latent > levels[second.astype(np.int64), record]).sum(axis=0)
                if not column.any():
                    column[rng.integers(people)] = 1
                values[:, piece * width + record] = column
        some, pair = rng.permutation(people), (width // 2, width // 2 + 10)
        values[:, list(pair)], rare[list(pair)] = 0.0, True
        values[some[:35], pair[0]] = 1.0
        values[some[30:90], pair[1]] = 1.0
        scales = values.std(axis=0)
        values -= np.where(rare, 0.0, values.mean(axis=0)).astype(np.float32)
        values /= scales
        return cls(values, scales.astype(np.float64), rare, second, width, pair)


class Case:
    """A trait: a yes/no one with this ``prevalence``, or a measured one of noise 1 that ``counted`` people have. They differ by a covariate, by ancestry and by the rest of the genome, all of which stays as it is. The first piece has a
    strong common record, a second piece another, and the first the pair. The tables are at the weights that the people have with these in."""

    def __init__(self, rng: np.random.Generator, people: People, records: int, prevalence: float | None, counted: np.ndarray) -> None:
        values, scales, width = people.values, people.scales, people.width
        size, count = values.shape
        self.people, self.measured, self.counted = people, prevalence is None, counted.astype(np.float64)
        common = [np.flatnonzero(~people.rare[first : first + width] & (scales[first : first + width] > 0.4)) + first for first in range(0, count, width)]
        strong = np.array([*(rng.choice(own) for own in common[:2]), *people.pair])
        effects, wide = rng.normal(0.0, np.sqrt(1.0 / records), count), np.full(count, 0.03**2) if self.measured else np.square(2.0 * scales)
        effects[strong] = [*([0.05, 0.02] if self.measured else [0.5, 0.15])[: len(common[:2])], 0.0, (1.0 if self.measured else 4.0) * scales[people.pair[1]]]
        wide[strong[:-2]] = effects[strong[:-2]].max() ** 2
        share = np.full(count, OFTEN)
        share[strong] = 0.5
        self.inverse, self.share = np.stack([np.full(count, float(records)), 1.0 / wide], axis=1), np.stack([1.0 - share, share], axis=1)
        self.pair = (values[:, list(people.pair)] > 0.0).any(axis=1)
        noise = rng.standard_normal(size)
        known = 1.5 * rng.standard_normal(size) + np.where(people.second, 1.0, 0.0) + rng.normal(0.0, 0.7, size)
        if self.measured:
            self.known, self.trait, self.weights = known, known + values @ effects + noise, self.counted
        else:
            low, high = -20.0, 20.0
            for _half in range(60):
                level = 0.5 * (low + high)
                low, high = (level, high) if expit(level + known).mean() < prevalence else (low, level)
            self.known = level + known
            self.trait = (rng.random(size) < expit(self.known + values @ effects)).astype(np.float64)
            chance = expit(self.known + values[:, strong] @ effects[strong])
            self.weights = chance * (1.0 - chance)
        covariates = np.stack([np.ones(size), known, people.second], axis=1)
        root = np.sqrt(self.weights)[:, None]
        # What the covariates explain at these weights goes out of the common records once and for all: their coefficients then stand for another choice of the same prediction.
        self.free = values - np.where(people.rare, 0.0, covariates @ (np.linalg.pinv(covariates * root) @ (values * root))).astype(np.float32)
        everybody = np.linalg.qr(covariates)[0]
        plain = values - np.where(people.rare, 0.0, everybody @ (everybody.T @ values)).astype(np.float32)
        self.own, self.shared = [], []
        for first in range(0, count, width):
            here = slice(first, first + width)
            own = np.asarray((self.free[:, here] * self.weights[:, None].astype(np.float32)).T @ self.free[:, here], dtype=np.float64)
            alike = np.asarray(plain[:, here].T @ plain[:, here], dtype=np.float64)
            scale = np.sqrt(np.diagonal(own) / np.diagonal(alike))
            self.own.append(own)
            self.shared.append(alike * scale[:, None] * scale)

    def slopes(self, seen: np.ndarray) -> np.ndarray:
        """The likelihood's slope by person where the chains predict ``seen`` [chain][person]."""
        return self.counted * (self.trait - (seen if self.measured else expit(seen)))

    def gained(self, seen: np.ndarray, step: np.ndarray) -> np.ndarray:
        """What each chain's log likelihood gains by a ``step``, added up over each person's part."""
        if self.measured:
            return (step * (self.trait - seen - 0.5 * step)) @ self.counted
        return np.sum(step * self.trait - (np.logaddexp(0.0, seen + step) - np.logaddexp(0.0, seen)), axis=1)

    def alone(self, few: float) -> np.ndarray:
        """Which records are drawn singly: the rare ones whose carriers' weights add up to less than ``few``, or all of them."""
        if np.isinf(few):
            return np.ones(self.people.rare.size, dtype=bool)
        return self.people.rare & (self.weights @ (self.people.values > 0.0) < few)

    def sampled(self, tables: list[np.ndarray], few: float, together: int, chains: int, burn: int, reads: int, seed: int) -> dict[str, np.ndarray]:
        """The scores' ``mean`` and ``square`` by half of the chains [half][person], how often a group's step was ``taken`` [group][chain], and the log ``ratio`` that decided it [group][read][chain]. So many pieces are drawn
        ``together``. The first half of the ``burn`` takes every step, about where the chain is: far from the posterior a wrong table would refuse nearly all."""
        rng, (people, count), width = np.random.default_rng(seed), self.free.shape, self.people.width
        alone, groups = self.alone(few), [slice(first, first + together * width) for first in range(0, count, together * width)]
        effects, centre, seen = np.zeros((chains, count)), np.zeros((chains, count)), np.repeat(self.known[None], chains, axis=0)
        average, kept, half, sums = np.zeros((chains, count)), 0, np.arange(chains) * 2 // chains, np.zeros((2, 2, people))
        taken, ratio = np.zeros((len(groups), chains)), np.zeros((len(groups), reads, chains))
        singly = []
        for group in groups:
            records = np.flatnonzero(alone[group]) + group.start
            carriers = [np.flatnonzero(self.free[:, record]) for record in records]
            sizes = [self.free[who, record].astype(np.float64) for who, record in zip(carriers, records, strict=True)]
            singly.append((records, np.cumsum([0, *(who.size for who in carriers)]), np.concatenate([np.empty(0, dtype=np.int64), *carriers]), np.concatenate([np.empty(0), *sizes])))
        for read in range(burn + reads):
            going = read >= burn // 2
            for number, group in enumerate(groups):
                if singly[number][0].size:
                    _singly(seen, effects, self.trait, *singly[number], self.inverse, self.share, rng.integers(0, 2**31, chains))
                places = np.flatnonzero(~alone[group]) + group.start
                if not places.size:
                    continue
                columns, begins = self.free[:, places], effects[:, places]
                about = centre[:, places] if going else begins
                there = seen - (begins - about).astype(np.float32) @ columns.T
                pull, moved, gain = (self.slopes(there).astype(np.float32) @ columns).astype(np.float64), np.empty_like(begins), np.zeros(chains)
                for piece in np.unique(places // width):
                    own = np.flatnonzero(places // width == piece)
                    inside = places[own] - piece * width
                    moved[:, own], more = _passes(
                        np.ascontiguousarray(tables[piece][np.ix_(inside, inside)]), *(np.ascontiguousarray(part[:, own]) for part in (pull, begins, about)), self.inverse[places[own]], self.share[places[own]],
                        rng.integers(0, 2**31, chains),
                    )
                    gain += more
                step = ((moved - begins).astype(np.float32) @ columns.T).astype(np.float64)
                gone = self.gained(seen, step) - gain
                go = np.log(rng.random(chains)) < gone if going else np.ones(chains, dtype=bool)
                effects[np.ix_(go, places)] = moved[go]
                seen[go] += step[go]
                if read >= burn:
                    taken[number] += go / reads
                    ratio[number, read - burn] = gone
            if read < burn:
                # Half of the chains go about the mean of the other half, which stands still from here on.
                average, kept = (average + effects, kept + 1) if read >= burn // 3 else (average, kept)
                if read in (burn // 2 - 1, burn - 1):
                    for own in (0, 1):
                        centre[half == own] = average[half != own].mean(axis=0) / kept
            else:
                score = seen - self.known
                for own in (0, 1):
                    sums[0, own] += score[half == own].mean(axis=0) / reads
                    sums[1, own] += np.square(score[half == own]).mean(axis=0) / reads
        return {"mean": sums[0], "square": sums[1], "taken": taken, "ratio": ratio}


def _against(found: dict[str, np.ndarray], right: dict[str, np.ndarray], who: np.ndarray) -> tuple[float, float]:
    (mean, own), (exact, spread) = ((values["mean"].mean(axis=0)[who], np.mean((values["square"].mean(axis=0) - np.square(values["mean"].mean(axis=0)))[who])) for values in (found, right))
    return float(np.sqrt(np.mean(np.square(mean - exact)) / spread)), float(own / spread)


def _by_chance(right: dict[str, np.ndarray], who: np.ndarray) -> tuple[float, float]:
    """``_against`` of two runs that differ in their random numbers alone, from one run's halves: these have half as many chains."""
    off, over = _against(*({name: right[name][[half]] for name in ("mean", "square")} for half in (0, 1)), who)
    return off / np.sqrt(2.0), 1.0 + (over - 1.0) / np.sqrt(2.0)


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--people", type=int, default=30_000)
    ask.add_argument("--records", type=int, nargs="+", default=[10_000_000, 98_304], help="how many the genome has: the pieces here are a few of them, and each small effect has its share")
    ask.add_argument("--traits", nargs="+", default=["small", "cases .01", "a fifth lacks it", "one ancestry"])
    ask.add_argument("--few", type=float, nargs="+", default=[10.0, 3.0])
    ask.add_argument("--chains", type=int, default=32)
    ask.add_argument("--burn", type=int, default=16)
    ask.add_argument("--reads", type=int, default=32)
    ask.add_argument("--seed", type=int, default=1)
    given = ask.parse_args()
    rng = np.random.default_rng(given.seed)
    whole, small = People.made(rng, given.people, 4, 1_024), People.made(rng, 3_000, 1, 128)
    print("trait\trecords\ttables\tfew\ttogether\ttaken_by_group\ttaken_least\tratio_by_group\tmeans_off\tcarriers_off\tvariance_over\tseconds", flush=True)
    for trait, records in itertools.product(given.traits, given.records):
        people, burn, reads = whole, given.burn, given.reads
        everybody, few = np.ones(len(whole.second), dtype=bool), given.few[0]
        if trait == "small":
            if records != given.records[-1]:
                continue
            people, records, everybody, burn, reads = small, 10_000, np.ones(len(small.second), dtype=bool), 40, 250
            case, ways = Case(rng, people, records, 0.1, everybody), [("none", np.inf, 1), ("own", few, 1), ("shared", few, 1)]
        elif trait == "cases .01":
            case, ways = Case(rng, people, records, 0.01, everybody), [("own", few, 1), *(("shared", least, 1) for least in given.few), ("shared", few, 4)]
        else:
            counted = people.second if trait == "one ancestry" else rng.random(everybody.size) > 0.2
            case, ways = Case(rng, people, records, None, counted), [("own", 0.0, 1), ("shared", 0.0, 1), ("shared", 0.0, 4)]
        right = None
        for number, (name, least, together) in enumerate(ways):
            began = time.perf_counter()
            found = case.sampled(case.own if name == "own" else case.shared, least, together, given.chains, burn, reads, 11 + number)
            (off, over), (carriers, _over) = (_by_chance(found, who) if right is None else _against(found, right, who) for who in (everybody, case.pair))
            right = right or found
            print(
                trait, records, name, least, together, " ".join(f"{share:.2f}" for share in found["taken"].mean(axis=1)), f"{found['taken'].min():.3f}", " ".join(f"{own.std():.2f}" for own in found["ratio"]),
                f"{off:.4f}", f"{carriers:.4f}", f"{over:.4f}", f"{time.perf_counter() - began:.0f}", sep="\t", flush=True,
            )


if __name__ == "__main__":
    main()
