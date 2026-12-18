"""Do rare records stop the draws that everybody's correlations guide, and what may the law be learned from?

``guided_draws`` takes or refuses a group of pieces' whole step by the people's exact likelihood. Here many records are rare, each effect is small or, now and then, wide, and few people are cases. Then the
parabola that guides the draws can promise a rare record's effect far more than its few carriers give, and one such record costs the whole step. With a ``curve`` the guide has the carriers' own likelihood for
these records, with all others at the centre: it stays one density, so the rule for taking a step stays right. The first piece has a pair: 35 people carry a record without an effect, and one in seven of
them another one whose carriers are at high risk. In the third piece half of the records have 5 to 20 carriers.

One line a case and way: how often a step is taken, on average, by each group of pieces, and at the least by a group and chain; the deviation of the log of the ratio that decides it, by group, whose square grows
with the pieces that are drawn at once; how far the scores' means are from the first line's over their deviation, for all people and for
those who carry one of the pair; the scores' variance over the first line's; and the mean chance that an effect is wide, with its error between chains, from the ``passes`` inside a step and ``after`` it,
by the people as they then stand. A law is learned from such chances. The first line's own distances are what two such runs would differ by.

    python -m benchmarks.averages.guided_rare --people 30000 --records 10000000 98304 --prevalence 0.01 0.002"""
from __future__ import annotations

import argparse
import itertools
import time

import numba
import numpy as np
from scipy.special import expit

PIECE, PASSES = 1_024, 10
STEEP, FLAT = 0.98, 0.90
"""How much of a haplotype's latent value the next record keeps, in the two ancestries."""
WIDE, OFTEN = 2.0, 0.01
"""The deviation of a wide effect in log odds per allele, and how often an effect is one."""
FEW = 3.0
"""A record whose carriers' weights add up to less has a curve."""
PAIR = (500, 510)


@numba.njit
def _beyond(step, size, weight, odds):
    """What a record's carriers say of a ``step`` from the centre beyond the parabola, with its slope and curvature."""
    value = slope = curvature = 0.0
    for one in range(size.shape[0]):
        away, before = size[one] * step, 1.0 / (1.0 + np.exp(-odds[one]))
        growth = np.expm1(away)
        whole = 1.0 + before * growth
        after = before * (1.0 + growth) / whole
        value += away * (before + 0.5 * weight[one] * away) - np.log(whole)
        slope += size[one] * (before + weight[one] * away - after)
        curvature += size[one] ** 2 * (weight[one] - after * (1.0 - after))
    return value, slope, curvature


@numba.njit
def _parts(line, square, centre, inverse, share, carriers):
    """A record's density given all others, as one normal density for small effects and one for wide ones: the log of their masses, their middles as steps from the centre, their precisions. With ``carriers`` it is Laplace's."""
    mass, middle, precision, curved = np.empty(2), np.empty(2), np.empty(2), carriers[0].shape[0] > 0
    longest = 1.0 / carriers[0].max() if curved else np.inf
    for part in range(2):
        at = 0.0
        for _turn in range(30 if curved else 1):
            _value, slope, curvature = _beyond(at, *carriers)
            sharp = square - curvature + inverse[part]
            step = min(max((line + slope - square * at - inverse[part] * (centre + at)) / sharp, -longest), longest)
            at += step
            if step * step * sharp < 1e-6:
                break
        value, _slope, curvature = _beyond(at, *carriers)
        middle[part], precision[part] = at, square - curvature + inverse[part]
        mass[part] = np.log(share[part]) + 0.5 * np.log(inverse[part] / precision[part]) + (line - 0.5 * square * at) * at + value - 0.5 * inverse[part] * (centre + at) ** 2
    return mass, middle, precision


@numba.njit
def _both(first, second):
    return max(first, second) + np.log1p(np.exp(-abs(first - second)))


@numba.njit
def _visit(line, square, centre, now, inverse, share, carriers):
    """The next step from the centre after ``now``, reversible for the record's density given all others, what the carriers say of it beyond ``now``'s, and the chance that the effect is wide."""
    mass, middle, precision = _parts(line, square, centre, inverse, share, carriers)
    wide, curved = 1.0 / (1.0 + np.exp(mass[0] - mass[1])), carriers[0].shape[0] > 0
    if curved:
        precision *= 0.5  # wider than Laplace's, since a likelihood falls more slowly on one side
    part = int(np.random.random() < wide)
    new, more = middle[part] + np.random.normal() / np.sqrt(precision[part]), 0.0
    if curved:
        worth, told = np.empty(2), np.empty(2)
        for one, step in enumerate((now, new)):
            told[one] = _beyond(step, *carriers)[0]
            prior = np.log(share) + 0.5 * np.log(inverse) - 0.5 * inverse * (centre + step) ** 2
            offered = np.log(np.array([1.0 - wide, wide]) + 1e-300) + 0.5 * np.log(precision) - 0.5 * precision * (step - middle) ** 2
            worth[one] = (line - 0.5 * square * step) * step + told[one] + _both(prior[0], prior[1]) - _both(offered[0], offered[1])
        if np.log(np.random.random()) < worth[1] - worth[0]:
            more = told[1] - told[0]
        else:
            new = now
    return new, more, wide


@numba.njit(parallel=True)
def _passes(table, pull, start, centre, inverse, share, counted, begins, size, weight, odds, seeds):
    """Each chain's effects [chain, record] after ``PASSES`` over a piece, forwards and backwards in turn, what the guide's density gains by it without the prior, and the mean chance that a ``counted`` effect is wide."""
    chains, records = start.shape
    found, gain, wide = start.copy(), np.empty(chains), np.zeros(chains)
    for chain in numba.prange(chains):
        np.random.seed(seeds[chain])
        own, middle = found[chain], centre[chain]
        slope, more = pull[chain] - table @ (own - middle), 0.0
        before = 0.5 * np.dot(own - middle, pull[chain] + slope)
        for turn in range(PASSES):
            for place in range(records):
                record = place if turn % 2 == 0 else records - 1 - place
                here, now, square = slice(begins[record], begins[record + 1]), own[record] - middle[record], table[record, record]
                new, told, chance = _visit(slope[record] + square * now, square, middle[record], now, inverse[record], share[record], (size[here], weight[here], odds[chain, here]))
                more += told
                wide[chain] += chance * counted[record]
                if new != now:
                    own[record] = middle[record] + new
                    slope -= table[record] * (new - now)
        gain[chain] = 0.5 * np.dot(own - middle, pull[chain] + slope) - before + more
    return found, gain, wide / (PASSES * counted.sum())


@numba.njit(parallel=True)
def _chances(squares, pull, effects, inverse, share, counted, begins, size, weight, odds):
    """Each chain's mean chance that a ``counted`` effect is wide, given all others where the chain is."""
    wide = np.zeros(effects.shape[0])
    for chain in numba.prange(effects.shape[0]):
        for record in range(effects.shape[1]):
            if counted[record] > 0.0:
                here = slice(begins[record], begins[record + 1])
                mass, _middle, _precision = _parts(pull[chain, record], squares[record], effects[chain, record], inverse[record], share[record], (size[here], weight[here], odds[chain, here]))
                wide[chain] += 1.0 / (1.0 + np.exp(mass[0] - mass[1]))
    return wide / counted.sum()


def _people(rng: np.random.Generator, people: int, pieces: int, rare: float, rarest: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardized genotypes [person][record] of independent pieces, their deviations, and who has the second ancestry: other frequencies, and correlations that reach less far. The share ``rare`` of the records is found in one ancestry
    alone, at a frequency between ``rarest`` and .02."""
    second = rng.random(people) < 0.3
    values = np.empty((people, pieces * PIECE), dtype=np.float32)
    for piece in range(pieces):
        common = rng.uniform(0.02, 0.5, PIECE)
        chance = np.stack([common, np.clip(rng.beta(common * 9.0, (1.0 - common) * 9.0), 0.005, 0.995)])
        few = np.flatnonzero(rng.random(PIECE) < (0.5 if piece == 2 else rare))
        chance[:, few] = 0.0
        there = rng.integers(0, 2, few.size)
        chance[there, few] = np.exp(rng.uniform(np.log(rarest), np.log(0.02), few.size))
        if piece == 2:
            chance[there, few] = rng.uniform(5.0, 20.0, few.size) / (2.0 * np.where(there, second.sum(), people - second.sum()))
        levels, keep = np.quantile(rng.standard_normal(1_000_001), 1.0 - chance), np.where(second, FLAT, STEEP)
        latent = rng.standard_normal((2, people))
        for record in range(PIECE):
            latent = keep * latent + np.sqrt(1.0 - keep**2) * rng.standard_normal((2, people))
            column = (latent > levels[second.astype(np.int64), record]).sum(axis=0)
            if not column.any():
                column[rng.integers(people)] = 1
            values[:, piece * PIECE + record] = column
    some = rng.permutation(people)
    values[:, list(PAIR)] = 0.0
    values[some[:35], PAIR[0]] = 1.0
    values[some[30:90], PAIR[1]] = 1.0
    scales = values.std(axis=0)
    values -= values.mean(axis=0)
    values /= scales
    return values, scales.astype(np.float64), second


class Case:
    """A yes/no trait whose people differ in risk by a covariate of deviation 1.5 on the log odds, by their ancestry and by the rest of the genome, which stays as it is. The first two pieces have a strong common
    record each, the first also the ``PAIR``. The tables are ``about`` the log odds with these in them."""

    def __init__(self, rng: np.random.Generator, values: np.ndarray, scales: np.ndarray, second: np.ndarray, prevalence: float, records: int) -> None:
        people, count = values.shape
        effects, wide = rng.normal(0.0, np.sqrt(1.0 / records), count), np.square(WIDE * scales)
        strong = np.array([*(piece * PIECE + rng.choice(np.flatnonzero(scales[piece * PIECE :][:PIECE] > 0.4)) for piece in (0, 1)), *PAIR])
        effects[strong], wide[strong[:2]] = [0.5, 0.15, 0.0, 4.0 * scales[PAIR[1]]], 0.1
        share = np.full(count, OFTEN)
        share[strong] = 0.5
        self.inverse, self.share, self.counted = np.stack([np.full(count, float(records)), 1.0 / wide], axis=1), np.stack([1.0 - share, share], axis=1), (share == OFTEN).astype(np.float64)
        self.pair = (values[:, list(PAIR)] > 0.0).any(axis=1)
        known = 1.5 * rng.standard_normal(people) + np.where(second, 1.0, 0.0) + rng.normal(0.0, 0.7, people)
        low, high = -20.0, 20.0
        for _half in range(60):
            level = 0.5 * (low + high)
            low, high = (level, high) if expit(level + known).mean() < prevalence else (low, level)
        self.known, self.case = level + known, rng.random(people) < expit(level + known + values @ effects)
        chance = expit(self.known + values[:, strong] @ effects[strong])
        self.weights = chance * (1.0 - chance)
        covariates = np.stack([np.ones(people), known, second], axis=1)
        root = np.sqrt(self.weights)[:, None]
        basis = np.linalg.qr(covariates * root)[0]
        # What the covariates explain at these weights goes out of the records once and for all: the coefficients of the covariates then stand for another choice of the same log odds.
        self.free = (values - (basis / root) @ (basis.T @ (values * root))).astype(np.float32)
        everybody = np.linalg.qr(covariates)[0]
        plain = values - (everybody @ (everybody.T @ values)).astype(np.float32)
        self.own, self.shared, self.curves, self.none = [], [], [], []
        for first in range(0, count, PIECE):
            here = slice(first, first + PIECE)
            own = np.asarray((self.free[:, here] * self.weights[:, None].astype(np.float32)).T @ self.free[:, here], dtype=np.float64)
            alike = np.asarray(plain[:, here].T @ plain[:, here], dtype=np.float64)
            scale = np.sqrt(np.diagonal(own) / np.diagonal(alike))
            self.own.append(own)
            self.shared.append(alike * scale[:, None] * scale)
            carriers = [np.flatnonzero(values[:, record] > 0.0) if scales[record] < 0.4 else np.empty(0, dtype=np.int64) for record in range(first, first + PIECE)]
            carriers = [who if self.weights[who].sum() < FEW else who[:0] for who in carriers]
            counts, who = np.array([own.size for own in carriers]), np.concatenate(carriers)
            self.curves.append((np.concatenate([[0], np.cumsum(counts)]), who, self.free[who, np.repeat(np.arange(first, first + PIECE), counts)].astype(np.float64), self.weights[who]))
            self.none.append((np.zeros(PIECE + 1, dtype=np.int64), who[:0], np.empty(0), np.empty(0)))

    def likelihood(self, odds: np.ndarray) -> np.ndarray:
        """Each chain's log likelihood, ``odds`` [person][chain]."""
        return np.sum(np.where(self.case[:, None], odds, 0.0) - np.logaddexp(0.0, odds), axis=0)

    def sampled(self, tables: list[np.ndarray], curve: bool, together: int, chains: int, burn: int, reads: int, seed: int) -> dict[str, np.ndarray]:
        """The scores' ``mean`` and ``square`` by half of the chains [half][person], how often a step was ``taken`` [group][chain], the log ``ratio`` that decided it [group][read][chain], and each chain's mean chance of a wide effect, from the ``passes`` and ``after`` the steps. So many
        pieces are drawn ``together``. The first half of the ``burn`` takes every step, about where the chain is."""
        rng, (people, count) = np.random.default_rng(seed), self.free.shape
        effects, centre, score = np.zeros((chains, count)), np.zeros((chains, count)), np.zeros((people, chains))
        average, kept, sums, taken = np.zeros((chains, count)), 0, np.zeros((2, 2, people)), np.zeros((count // (together * PIECE), chains))
        half, cases, passes, after = np.arange(chains) * 2 // chains, self.case[:, None].astype(np.float64), np.zeros(chains), np.zeros(chains)
        ratio = np.zeros((taken.shape[0], reads, chains))
        for read in range(burn + reads):
            going = read >= burn // 2
            for first in range(0, count, together * PIECE):
                here = slice(first, first + together * PIECE)
                columns, begins = self.free[:, here], effects[:, here].copy()
                about = centre[:, here] if going else begins
                odds = self.known[:, None] + score
                there = odds - columns @ (begins - about).T.astype(np.float32) if going else odds
                pull = (columns.T @ (cases - expit(there)).astype(np.float32)).T.astype(np.float64)
                moved, gain, parts = np.empty_like(begins), np.zeros(chains), range(first // PIECE, first // PIECE + together)
                lists = self.curves if curve else self.none
                for part in parts:
                    own, every = slice(part * PIECE - first, (part + 1) * PIECE - first), slice(part * PIECE, (part + 1) * PIECE)
                    starts, who, size, weight = lists[part]
                    moved[:, own], more, wide = _passes(
                        tables[part], *(np.ascontiguousarray(values[:, own]) for values in (pull, begins, about)), self.inverse[every], self.share[every], self.counted[every], starts, size, weight,
                        np.ascontiguousarray(there[who].T), rng.integers(0, 2**31, chains),
                    )
                    gain += more
                    if read >= burn:
                        passes += wide / (reads * len(tables))
                step = (columns @ (moved - begins).T.astype(np.float32)).astype(np.float64)
                gone = self.likelihood(odds + step) - self.likelihood(odds) - gain
                go = np.log(rng.random(chains)) < gone if going else np.ones(chains, dtype=bool)
                effects[np.ix_(go, np.arange(first, first + together * PIECE))] = moved[go]
                score[:, go] += step[:, go]
                if read >= burn:
                    taken[first // (together * PIECE)] += go / reads
                    ratio[first // (together * PIECE), read - burn] = gone
                    odds = self.known[:, None] + score
                    pull = (columns.T @ (cases - expit(odds)).astype(np.float32)).T.astype(np.float64)
                    for part in parts:
                        own, every = slice(part * PIECE - first, (part + 1) * PIECE - first), slice(part * PIECE, (part + 1) * PIECE)
                        starts, who, size, weight = self.curves[part]
                        after += _chances(
                            np.diagonal(self.own[part]).copy(), np.ascontiguousarray(pull[:, own]), np.ascontiguousarray(effects[:, every]), self.inverse[every], self.share[every], self.counted[every], starts, size, weight,
                            np.ascontiguousarray(odds[who].T),
                        ) / (reads * len(tables))
            if read < burn:
                # Half of the chains go about the mean of the other half, which stands still from here on.
                average, kept = (average + effects, kept + 1) if read >= burn // 3 else (average, kept)
                if read in (burn // 2 - 1, burn - 1):
                    for own in (0, 1):
                        centre[half == own] = average[half != own].mean(axis=0) / kept
            else:
                for own in (0, 1):
                    sums[0, own] += score[:, half == own].mean(axis=1) / reads
                    sums[1, own] += np.square(score[:, half == own]).mean(axis=1) / reads
        return {"mean": sums[0], "square": sums[1], "taken": taken, "ratio": ratio, "passes": passes, "after": after}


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
    ask.add_argument("--prevalence", type=float, nargs="+", default=[0.01, 0.002])
    ask.add_argument("--rare", type=float, default=0.3)
    ask.add_argument("--rarest", type=float, default=0.0003)
    ask.add_argument("--pieces", type=int, default=4)
    ask.add_argument("--together", type=int, nargs="+", default=[1, 4], help="how many pieces are drawn at once")
    ask.add_argument("--chains", type=int, default=32)
    ask.add_argument("--burn", type=int, default=16)
    ask.add_argument("--reads", type=int, default=32)
    ask.add_argument("--seed", type=int, default=1)
    given = ask.parse_args()
    rng = np.random.default_rng(given.seed)
    values, scales, second = _people(rng, given.people, given.pieces, given.rare, given.rarest)
    print("records\tprevalence\ttables\tcurve\ttogether\ttaken\ttaken_by_group\ttaken_least\tratio_by_group\tmeans_off\tcarriers_off\tvariance_over\tpasses\tpasses_error\tafter\tafter_error\tseconds", flush=True)
    for records, prevalence in itertools.product(given.records, given.prevalence):
        case, right = Case(rng, values, scales, second, prevalence, records), None
        everybody = np.ones(given.people, dtype=bool)
        for number, (name, tables, curve, together) in enumerate([("own", case.own, True, 1), ("shared", case.shared, False, 1), *(("shared", case.shared, True, together) for together in given.together)]):
            began = time.perf_counter()
            found = case.sampled(tables, curve, together, given.chains, given.burn, given.reads, 11 + number)
            (off, over), (carriers, _over) = (_by_chance(found, who) if right is None else _against(found, right, who) for who in (everybody, case.pair))
            right = right or found
            learned = (f"{figure:.6f}" for way in ("passes", "after") for figure in (found[way].mean(), found[way].std(ddof=1) / np.sqrt(given.chains)))
            taken = found["taken"]
            print(
                records, prevalence, name, "yes" if curve else "no", together, f"{taken.mean():.3f}", " ".join(f"{share:.2f}" for share in taken.mean(axis=1)), f"{taken.min():.3f}", " ".join(f"{own.std():.2f}" for own in found["ratio"]),
                f"{off:.4f}", f"{carriers:.4f}", f"{over:.4f}", *learned, f"{time.perf_counter() - began:.0f}", sep="\t", flush=True,
            )


if __name__ == "__main__":
    main()
