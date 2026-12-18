"""Can every yes/no trait be drawn by everybody's correlations and still be exact?

A sampler passes a step on inside a piece by a table of correlations. A yes/no trait's are those at its own people's weights, so each trait needs tables of its own, made again in every read. Here a
table only guides the draw. The passes over a piece go forwards and backwards in turn, so they are reversible for the density that the table stands for, about a place that doesn't depend on
where the chain is (``centre``). Then the whole step is taken or refused by the people's exact likelihood before and after it, which the products with the step give anyway (Liu 2001, the surrogate
transition method). What a wrong table costs is refused steps, never a wrong posterior.

One line a case and way: how often a step is taken, by all groups of pieces that are drawn at once, by those with a strong record, and by the group and chain that took the fewest; how far the mean scores are from those of the exact way with each trait's own tables, in posterior standard deviations, and the scores' variance over
that way's. The first line of a case is that way itself: what its two halves of chains differ by, as two runs would by chance. ``--records`` is how many the genome has: the pieces here are a few of them, and each effect has its share.

    python -m benchmarks.averages.guided_draws --people 30000 --records 10000000 98304 --prevalence 0.2 0.01"""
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


@numba.njit(parallel=True, cache=False)
def _passes(table, pull, start, centre, inverse, seeds):
    """Each chain's effects [chain, record] after ``PASSES`` over a piece, forwards and backwards in turn, and what the density that the ``table`` stands for gains by it, without the prior."""
    chains, records = start.shape
    found, gain = start.copy(), np.empty(chains)
    for chain in numba.prange(chains):
        np.random.seed(seeds[chain])
        own, slope = found[chain], pull[chain] - table @ (start[chain] - centre[chain])
        before = 0.5 * np.dot(own - centre[chain], pull[chain] + slope)
        for turn in range(PASSES):
            for place in range(records):
                record = place if turn % 2 == 0 else records - 1 - place
                precision = table[record, record] + inverse[record]
                step = (slope[record] + table[record, record] * own[record]) / precision + np.random.normal() / np.sqrt(precision) - own[record]
                own[record] += step
                slope -= table[record] * step
        gain[chain] = 0.5 * np.dot(own - centre[chain], pull[chain] + slope) - before
    return found, gain


def _people(rng: np.random.Generator, people: int, pieces: int) -> tuple[np.ndarray, np.ndarray]:
    """Standardized genotypes [person][record] of independent pieces, and who has the second ancestry: other frequencies, and correlations that reach less far."""
    second = rng.random(people) < 0.3
    values = np.empty((people, pieces * PIECE), dtype=np.float32)
    for piece in range(pieces):
        common = rng.uniform(0.02, 0.5, PIECE)
        chance = np.stack([common, np.clip(rng.beta(common * 9.0, (1.0 - common) * 9.0), 0.005, 0.995)])
        levels, keep = np.quantile(rng.standard_normal(1_000_001), 1.0 - chance), np.where(second, FLAT, STEEP)
        latent = rng.standard_normal((2, people))
        for record in range(PIECE):
            latent = keep * latent + np.sqrt(1.0 - keep**2) * rng.standard_normal((2, people))
            values[:, piece * PIECE + record] = (latent > levels[second.astype(np.int64), record]).sum(axis=0)
    values -= values.mean(axis=0)
    values /= values.std(axis=0)
    return values, second


class Case:
    """A yes/no trait whose people differ in risk by a covariate of deviation ``spread`` on the log odds, by their ancestry and by the rest of the genome, which stays as it is. The first two pieces have a
    strong record each. The tables, and the parabola where there is one, are ``about`` the log odds with these two in them."""

    def __init__(self, rng: np.random.Generator, values: np.ndarray, second: np.ndarray, prevalence: float, records: int, spread: float) -> None:
        people, count = values.shape
        self.variance = np.full(count, 1.0 / records)
        effects = rng.normal(0.0, np.sqrt(self.variance))
        strong = rng.choice(PIECE, 2) + [0, PIECE]
        effects[strong], self.variance[strong], self.strong = [0.5, 0.15], 0.1, strong // PIECE
        known = spread * rng.standard_normal(people) + np.where(second, 1.0, 0.0) + rng.normal(0.0, 0.7, people)
        low, high = -20.0, 20.0
        for _half in range(60):
            level = 0.5 * (low + high)
            low, high = (level, high) if expit(level + known).mean() < prevalence else (low, level)
        self.known, self.case = level + known, rng.random(people) < expit(level + known + values @ effects)
        # A sampler writes the parabola about where its chains have come to, which for a strong record is near its true effect.
        self.about = self.known + values[:, strong] @ effects[strong]
        chance = expit(self.about)
        self.weights = chance * (1.0 - chance)
        covariates = np.stack([np.ones(people), known, second], axis=1)
        root = np.sqrt(self.weights)[:, None]
        basis = np.linalg.qr(covariates * root)[0]
        # What the covariates explain at these weights goes out of the records once and for all: the coefficients of the covariates then stand for another choice of the same log odds.
        self.free = (values - (basis / root) @ (basis.T @ (values * root))).astype(np.float32)
        everybody = np.linalg.qr(covariates)[0]
        plain = values - (everybody @ (everybody.T @ values)).astype(np.float32)
        self.own, self.shared = [], []
        for first in range(0, count, PIECE):
            here = slice(first, first + PIECE)
            own = np.asarray((self.free[:, here] * self.weights[:, None].astype(np.float32)).T @ self.free[:, here], dtype=np.float64)
            alike = np.asarray(plain[:, here].T @ plain[:, here], dtype=np.float64)
            scale = np.sqrt(np.diagonal(own) / np.diagonal(alike))
            self.own.append(own)
            self.shared.append(alike * scale[:, None] * scale)

    def likelihood(self, odds: np.ndarray) -> np.ndarray:
        """Each chain's log likelihood, ``odds`` [person][chain]."""
        return np.sum(np.where(self.case[:, None], odds, 0.0) - np.logaddexp(0.0, odds), axis=0)

    def sampled(self, tables: list[np.ndarray], exact: bool, together: int, chains: int, burn: int, reads: int, seed: int) -> dict[str, np.ndarray]:
        """The scores' means and squares by half of the chains [half][person], and how often a step was ``taken``: by all groups, by those with a strong record and at the least by a group and chain. ``exact``: by the
        likelihood, else always and by the parabola, as a table is used without that. So many pieces are drawn ``together``. The first half of the ``burn`` takes every step, about where the chain is:
        far from the posterior a wrong table would refuse nearly all."""
        rng, (people, count) = np.random.default_rng(seed), self.free.shape
        effects, centre, score = np.zeros((chains, count)), np.zeros((chains, count)), np.zeros((people, chains))
        average, kept, sums, taken = np.zeros((chains, count)), 0, np.zeros((2, 2, people)), np.zeros((count // (together * PIECE), chains))
        half, inverse, cases = np.arange(chains) * 2 // chains, 1.0 / self.variance, self.case[:, None].astype(np.float64)
        for read in range(burn + reads):
            going = exact and read >= burn // 2
            for first in range(0, count, together * PIECE):
                here = slice(first, first + together * PIECE)
                columns, begins = self.free[:, here], effects[:, here].copy()
                about = centre[:, here] if going else begins
                odds = self.known[:, None] + score
                there = odds - columns @ (begins - about).T.astype(np.float32) if going else odds
                left = cases - (expit(there) if exact else expit(self.about)[:, None] + self.weights[:, None] * (there - self.about[:, None]))
                pull, moved, gain = (columns.T @ left.astype(np.float32)).T.astype(np.float64), np.empty_like(begins), np.zeros(chains)
                for part in range(together):
                    own = slice(part * PIECE, (part + 1) * PIECE)
                    moved[:, own], more = _passes(
                        tables[first // PIECE + part], *(np.ascontiguousarray(values[:, own]) for values in (pull, begins, about)), inverse[here][own], rng.integers(0, 2**31, chains),
                    )
                    gain += more
                step = (columns @ (moved - begins).T.astype(np.float32)).astype(np.float64)
                go = np.ones(chains, dtype=bool)
                if going:
                    go = np.log(rng.random(chains)) < self.likelihood(odds + step) - self.likelihood(odds) - gain
                effects[np.ix_(go, np.arange(first, first + together * PIECE))] = moved[go]
                score[:, go] += step[:, go]
                if read >= burn:
                    taken[first // (together * PIECE)] += go / reads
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
        return {"mean": sums[0], "square": sums[1], "taken": np.array([taken.mean(), taken[np.unique(self.strong // together)].mean(), taken.min()])}


def _against(found: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> tuple[float, float]:
    (mean, own), (exact, spread) = ((values["mean"].mean(axis=0), np.mean(values["square"].mean(axis=0) - np.square(values["mean"].mean(axis=0)))) for values in (found, right))
    return float(np.sqrt(np.mean(np.square(mean - exact)) / spread)), float(own / spread)


def _by_chance(right: dict[str, np.ndarray]) -> tuple[float, float]:
    """``_against`` of two runs that differ in their random numbers alone, from one run's halves: these have half as many chains."""
    off, over = _against(*({name: right[name][[half]] for name in ("mean", "square")} for half in (0, 1)))
    return off / np.sqrt(2.0), 1.0 + (over - 1.0) / np.sqrt(2.0)


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--people", type=int, default=30_000)
    ask.add_argument("--records", type=int, nargs="+", default=[10_000_000, 98_304])
    ask.add_argument("--prevalence", type=float, nargs="+", default=[0.2, 0.01])
    ask.add_argument("--spread", type=float, nargs="+", default=[1.5])
    ask.add_argument("--pieces", type=int, default=4)
    ask.add_argument("--together", type=int, nargs="+", default=[1, 2, 4], help="how many pieces are drawn at once")
    ask.add_argument("--chains", type=int, default=32)
    ask.add_argument("--burn", type=int, default=20)
    ask.add_argument("--reads", type=int, default=50)
    ask.add_argument("--seed", type=int, default=1)
    given = ask.parse_args()
    rng = np.random.default_rng(given.seed)
    values, second = _people(rng, given.people, given.pieces)
    print("records\tprevalence\tspread\ttables\texact\ttogether\ttaken\ttaken_strong\ttaken_least\tmeans_off\tvariance_over\tseconds", flush=True)
    for records, prevalence, spread in itertools.product(given.records, given.prevalence, given.spread):
        case = Case(rng, values, second, prevalence, records, spread)

        def told(name: str, tables: list[np.ndarray], exact: bool, together: int, seed: int, right: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
            began = time.perf_counter()
            found = case.sampled(tables, exact, together, given.chains, given.burn, given.reads, seed)
            off, over = _by_chance(found) if right is None else _against(found, right)
            print(records, prevalence, spread, name, "yes" if exact else "no", together, *(f"{share:.3f}" for share in found["taken"]), f"{off:.4f}", f"{over:.4f}", f"{time.perf_counter() - began:.0f}", sep="\t", flush=True)
            return found

        right = told("own", case.own, True, 1, 11)
        for name, tables in (("own", case.own), ("shared", case.shared)):
            told(name, tables, False, 1, 12, right)
        for together in given.together:
            told("shared", case.shared, True, together, 13, right)


if __name__ == "__main__":
    main()
