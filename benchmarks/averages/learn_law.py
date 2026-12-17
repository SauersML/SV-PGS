"""A law of the effects learned from samples of them, with no bound: steps along the exact log evidence's slope.

    python -m benchmarks.averages.learn_law COHORT OUT TRAIT... [--starts few many wide] [--take 1] [--rounds 60] [--sweeps 40]

    python -m benchmarks.averages.learn_law COHORT OUT TRAIT... --widths 4.2 3 --total -12.58

COHORT is one of ``law_test``, with its products; OUT/TRAIT.START.npz is a law for ``law_test test``. Beside each law stands the r2 of its own effects' means
outside the fit, from ``--last`` more rounds with the law held, and that of the true law from the same chain.

A record acts with chance p and its effect then has a variance per standard deviation that is log-normal; otherwise its variance is one small number. Four numbers say this for the trait: p,
the middle and the width of the log-normal, and the small variance. Every column of the records (frequency, structural variants, annotations) has two more: what it adds to the log odds of
acting and to the log variance.

A round goes on with a Gibbs chain of all effects with the law held, a stretch of ``REGION`` neighbouring records at a time and a quarter of the stretches side by side, each with what the others explain
taken off. It gives the slope of the exact log evidence in all numbers: each record's own part is its conditional mean, given the effects of the others. The slopes of pieces of the stretches
scatter, and the sum of their products is the information about the numbers. For the errors and intervals one half of a chain's sweeps is multiplied with the other, which leaves the sampling
error out of it. A step is Newton's with this information. Each column's two numbers have a normal prior around 0 whose width is fitted anew in every round from the local quadratic, so a
column is never switched off for good, and none that explains nothing keeps an effect. In the second half of the rounds the steps shrink and the numbers are averaged. The noise is what the
effects leave of the trait. With ``--take`` the law is learned on every so many-th stretch alone, and the others stay in the noise."""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmarks.averages.law_slopes import placed
from benchmarks.law_test import NAMES, STRUCTURAL, Trait, commit, write_law
from benchmarks.simulate import CODES_PER_ALLELE
from sv_pgs.compiled import compiled

REGION = 1500
SIDE_BY_SIDE = 4
"""One in so many stretches moves at a time."""
LINK = 0.3
SPREAD = np.arange(-4.5, 4.51, 0.5)
"""The nodes of the log-normal, in its widths: fewer than one record in 100,000 lies beyond the last, though at a width of 4.2 it would have a quarter of the expected variance."""
SHARES = np.exp(-0.5 * SPREAD**2) / np.exp(-0.5 * SPREAD**2).sum()
PIECES = 6
"""Of a region, whose slopes make the information."""
TRAIT = ("log odds of acting", "log variance", "log width", "log small variance")
PRIOR_SPREAD = np.array([2.5, 3.0, 0.7, 3.0])
WIDTHS = np.exp(np.linspace(np.log(0.01), np.log(4.0), 25))
"""Of a column's prior."""


@compiled(nogil=True, error_model="numpy")
def sampled(gram, products, omega, noise, chance, middle, width, small, pairs, effect, sweeps, burn, seed):
    """Gibbs sweeps over a stretch's effects, with exchanges between linked records after each; ``products`` and ``omega`` are over the noise. Moves ``effect`` and gives
    for every record in each half of the sweeps the mean of: acting or not, less the chance; the slopes in the log variance, in the width and in the small variance. And the products left over, and
    the effects' means given the others."""
    np.random.seed(seed)
    count, size = omega.shape[0], SPREAD.shape[0] + 1
    variance, within, height, log_weight = np.empty((count, size)), np.empty((count, size)), np.empty((count, size)), np.empty((count, size))
    for j in range(count):
        for m in range(size):
            variance[j, m] = np.exp(small[j] if m == 0 else middle[j] + width * SPREAD[m - 1])
            log = np.log(1.0 - chance[j]) if m == 0 else np.log(chance[j] * SHARES[m - 1])
            within[j, m] = variance[j, m] / (1.0 + variance[j, m] * omega[j])
            height[j, m], log_weight[j, m] = log - 0.5 * np.log1p(variance[j, m] * omega[j]), log - 0.5 * np.log(variance[j, m])
    field, score, mean, slopes, kept = np.empty(count, np.float32), np.empty(size), np.zeros(count), np.zeros((2, 4, count)), sweeps - burn
    for turn in range(sweeps):
        if turn % 100 == 0:
            exact = products.copy()
            for j in range(count):
                for i in range(count):
                    exact[i] -= gram[j, i] * (effect[j] / noise)
            for i in range(count):
                field[i] = exact[i]
        half = 2 * max(turn - burn, 0) // kept
        for j in range(count):
            shift = field[j] + omega[j] * effect[j]
            square, top, total = 0.5 * shift * shift, -1e300, 0.0
            for m in range(size):
                score[m] = height[j, m] + within[j, m] * square
                top = max(top, score[m])
            for m in range(size):
                score[m] = np.exp(score[m] - top)
                total += score[m]
            if turn >= burn:
                centre = 0.0
                for m in range(size):
                    part = score[m] / total
                    centre += part * within[j, m]
                    slope = 0.5 * part * ((within[j, m] + (within[j, m] * shift) ** 2) / variance[j, m] - 1.0)
                    if m == 0:
                        slopes[half, 0, j] += 1.0 - part - chance[j]
                        slopes[half, 3, j] += slope
                    else:
                        slopes[half, 1, j] += slope
                        slopes[half, 2, j] += slope * SPREAD[m - 1] * width
                mean[j] += centre * shift
            reach, m = np.random.random() * total, 0
            while m < size - 1 and reach > score[m]:
                reach -= score[m]
                m += 1
            new = within[j, m] * shift + np.sqrt(within[j, m]) * np.random.standard_normal()
            step, row = np.float32((new - effect[j]) / noise), gram[j]
            effect[j] = new
            for i in range(count):
                field[i] -= row[i] * step
        for _proposal in range(count // 4 if pairs.shape[0] else 0):
            at = np.random.randint(pairs.shape[0])
            j, k = pairs[at, 0], pairs[at, 1]
            scale, sign = np.sqrt(omega[k] / omega[j]), 1.0 if gram[j, k] > 0 else -1.0
            new_j, new_k = sign * effect[k] * scale, sign * effect[j] / scale
            step_j, step_k = new_j - effect[j], new_k - effect[k]
            change = field[j] * step_j + field[k] * step_k - 0.5 * (omega[j] * step_j**2 + 2.0 * gram[j, k] / noise * step_j * step_k + omega[k] * step_k**2)
            for r, value, way in ((j, new_j, 1.0), (k, new_k, 1.0), (j, effect[j], -1.0), (k, effect[k], -1.0)):
                top, total = -1e300, 0.0
                for m in range(size):
                    score[m] = log_weight[r, m] - 0.5 * value * value / variance[r, m]
                    top = max(top, score[m])
                for m in range(size):
                    total += np.exp(score[m] - top)
                change += way * (top + np.log(total))
            if np.log(np.random.random()) < change:
                effect[j], effect[k] = new_j, new_k
                for i in range(count):
                    field[i] -= gram[j, i] * np.float32(step_j / noise) + gram[k, i] * np.float32(step_k / noise)
    return 2.0 * slopes / kept, field, mean / kept


Law = tuple[np.ndarray, np.ndarray, float, np.ndarray]
"""Every record's chance to act, middle of the log variance per standard deviation if it does, its width, and every record's small one."""


def each(numbers: np.ndarray, columns: np.ndarray) -> Law:
    own = columns.shape[1]
    more = columns @ numbers[4 + own :]
    odds = numbers[0] + columns @ numbers[4 : 4 + own]
    return np.clip(1.0 / (1.0 + np.exp(-odds)), 1e-12, 1.0 - 1e-12), numbers[1] + more, float(np.exp(numbers[2])), numbers[3] + more


def slopes_of(parts: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """[halves, pieces, numbers] from ``sampled``'s slopes of one region's records."""
    whole = np.concatenate([parts.transpose(0, 2, 1), parts[:, 0, :, None] * columns, (parts[:, 1] + parts[:, 3])[:, :, None] * columns], axis=2)
    borders = np.linspace(0, len(columns), PIECES + 1).astype(int)[:-1]
    return np.add.reduceat(whole, borders, axis=1)


def information(slopes: list[np.ndarray], halves: bool) -> np.ndarray:
    """From the pieces' slopes, neighbours in a region counted together. ``halves``: one half of the sweeps against the other, which leaves the sampling error out."""
    size = slopes[0].shape[2]
    found, pieces = np.zeros((size, size)), sum(own.shape[1] for own in slopes)
    middle = sum(own.sum(axis=1) for own in slopes) / pieces
    for own in slopes:
        first, second = own - middle[:, None] if halves else (own - middle[:, None]).mean(axis=0)[None].repeat(2, axis=0)
        found += first.T @ second + 0.5 * (first[1:].T @ second[:-1] + first[:-1].T @ second[1:])
    values, vectors = np.linalg.eigh(0.5 * (found + found.T))
    return (vectors * np.maximum(values, 0.0)) @ vectors.T


def widths(matrix: np.ndarray, linear: np.ndarray, base: np.ndarray, columns: int, old: np.ndarray) -> np.ndarray:
    """Each column's prior width, the one with the highest evidence of the quadratic -1/2 x'Mx + b'x, column after column; half-normal beforehand."""
    found = old.copy()

    def height(tried: np.ndarray) -> float:
        prior = np.concatenate([base, np.tile(tried**-2.0, 2)])
        whole = matrix + np.diag(prior)
        return float(0.5 * linear @ np.linalg.solve(whole, linear) - 0.5 * np.linalg.slogdet(whole)[1] + 0.5 * np.log(prior).sum() - 0.5 * np.square(tried).sum())

    for _turn in range(2):
        for column in range(columns):
            tried = [np.where(np.arange(columns) == column, width, found) for width in WIDTHS]
            found = tried[int(np.argmax([height(one) for one in tried]))]
    return found


def start(name: str, mean: float, columns: int) -> np.ndarray:
    """``mean``: an effect's expected variance per standard deviation."""
    chance, width = {"few": (0.003, 1.0), "many": (0.2, 1.0), "wide": (0.95, 4.2)}[name]
    first = np.array([np.log(chance / (1.0 - chance)), np.log(mean / chance) - 0.5 * width**2, np.log(width), np.log(0.05 * mean)])
    return np.concatenate([first, np.zeros(2 * columns)])


@dataclass(frozen=True)
class Products:
    """A trait's products with the records and theirs with each other, beyond the covariates, in the store's codes."""

    gram: np.ndarray
    scores: np.ndarray
    square: float
    """The trait's own."""
    people: int
    stretches: list[np.ndarray]
    pairs: list[np.ndarray]

    @classmethod
    def of(cls, gram: np.ndarray, scores: np.ndarray, square: float, people: int, take: int) -> Products:
        diagonal, starts = np.diag(gram).astype(np.float64), range(0, len(gram), REGION)
        stretches = [np.arange(first, min(first + REGION, len(gram))) for first in starts][take // 2 :: take]
        pairs = []
        for rows in stretches:
            own = np.abs(gram[rows[0] : rows[-1] + 1, rows[0] : rows[-1] + 1])
            pairs.append(np.argwhere(np.triu(own > LINK * np.sqrt(np.maximum(diagonal[rows, None] * diagonal[rows], 1.0)), 1)))
        return cls(gram, scores.astype(np.float64), square, people, stretches, pairs)

    def level(self) -> float:
        """An effect's mean variance per standard deviation, from the products' squares alone."""
        diagonal, above, links, noise = np.diag(self.gram).astype(np.float64), 0.0, 0.0, self.square / self.people
        for rows in self.stretches:
            there = diagonal[rows] > 0.0
            own = np.square(self.gram[rows[0] : rows[-1] + 1, rows[0] : rows[-1] + 1], dtype=np.float64)
            above += float((np.square(self.scores[rows][there]) / (diagonal[rows][there] * noise) - 1.0).sum())
            links += float((own[np.ix_(there, there)] / diagonal[rows][there]).sum(axis=1) @ (1.0 / diagonal[rows][there])) * self.people / noise
        return max(above, 1.0) / links


def swept(products: Products, law: Law, effect: np.ndarray, noise: float, burn: int, sweeps: int, seed: int, pool: ThreadPoolExecutor) -> tuple[list[np.ndarray], np.ndarray, float]:
    """One round: moves ``effect`` and gives each stretch's slopes by record, the effects' means and the noise that the effects leave."""
    gram, (chance, middle, width, small) = products.gram, law
    plain = np.diag(gram).astype(np.float64)
    per_deviation = np.where(plain > 0.0, -np.log(np.maximum(plain, 1.0) / products.people), 0.0)
    diagonal = np.maximum(plain, 1e-9)  # a record that is the same in everybody keeps its law and says nothing
    explained, means = np.zeros(len(products.stretches)), np.zeros(len(gram))

    def one(at: int, held: np.ndarray) -> np.ndarray:
        rows = products.stretches[at]
        here = slice(rows[0], rows[-1] + 1)
        own, mine, to_code = np.ascontiguousarray(gram[here, here]), effect[here].copy(), per_deviation[here]
        pull = (products.scores[here] - gram[here] @ held + own @ mine.astype(np.float32)) / noise
        slopes, field, means[here] = sampled(own, pull, diagonal[here] / noise, noise, chance[here], middle[here] + to_code, width, small[here] + to_code, products.pairs[at], mine, burn + sweeps, burn, seed + at)
        effect[here] = mine
        explained[at] = mine @ (products.scores[here] + noise * field)
        return slopes

    found: list[np.ndarray] = [np.zeros(0)] * len(products.stretches)
    for first in range(SIDE_BY_SIDE):
        group = list(range(first, len(products.stretches), SIDE_BY_SIDE))
        for at, slopes in zip(group, pool.map(one, group, [effect.astype(np.float32)] * len(group))):
            found[at] = slopes
    variance = products.square / products.people
    return found, means, float(np.clip(variance - explained.sum() / products.people, 0.05 * variance, variance))


def means_of(products: Products, law: Law, rounds: int, seed: int, pool: ThreadPoolExecutor) -> np.ndarray:
    """The effects' means with the law held, per code."""
    effect, noise, total = np.zeros(len(products.gram)), products.square / products.people, np.zeros(len(products.gram))
    for turn in range(rounds):
        _slopes, means, noise = swept(products, law, effect, noise, 0, 10, seed + 1000 * turn, pool)
        if turn >= rounds // 5:
            total += means
    return total / (rounds - rounds // 5)


def learn(products: Products, columns: np.ndarray, name: str, rounds: int, sweeps: int, pool: ThreadPoolExecutor, seed: int) -> dict:
    """The numbers, their covariance, the noise and the way there."""
    began, count = time.perf_counter(), columns.shape[1]
    numbers, noise, effect = start(name, products.level(), count), products.square / products.people, np.zeros(len(products.gram))
    centre = np.concatenate([[np.log(0.01 / 0.99), numbers[1], 0.0, numbers[3]], np.zeros(2 * count)])
    base, spread = PRIOR_SPREAD**-2.0, np.full(count, 1.0)
    matrix, late, exact, way = None, [], [], []
    for turn in range(rounds):
        parts, _means, noise = swept(products, each(numbers, columns), effect, noise, sweeps if turn == 0 else sweeps // 8, sweeps, seed + 1000 * turn, pool)
        slopes = [slopes_of(own, columns[rows]) for own, rows in zip(parts, products.stretches)]
        fresh, slope = information(slopes, False), sum(part.sum(axis=1).mean(axis=0) for part in slopes)
        matrix = fresh if matrix is None else 0.7 * matrix + 0.3 * fresh
        spread = widths(matrix, slope + matrix @ (numbers - centre), base, count, spread)
        prior = np.concatenate([base, np.tile(spread**-2.0, 2)])
        step = np.linalg.solve(matrix + np.diag(prior), slope - prior * (numbers - centre))
        gain = float(0.5 * step @ (slope - prior * (numbers - centre)))
        step *= min(1.0, 1.0 / np.abs(step).max()) / max(1.0, (turn - rounds // 2) / 2.0)
        numbers = numbers + step
        if turn >= rounds // 2:
            late.append(numbers)
            exact.append(information(slopes, True))
        if turn % max(rounds // 6, 1) == 0 or turn == rounds - 1:
            way.append({"round": turn, "promised": round(gain, 2), "noise": round(noise, 5), "numbers": np.round(numbers[:4], 2).tolist()})
    return {"numbers": np.mean(late, axis=0), "covariance": np.linalg.inv(np.mean(exact, axis=0) + np.diag(prior)), "widths": spread, "way": way, "seconds": round(time.perf_counter() - began, 1)}


def along_widths(products: Products, total: float, offset: np.ndarray, widths: list[float], rounds: int, sweeps: int, pool: ThreadPoolExecutor, seed: int) -> list[dict]:
    """The exact log evidence's slope in the log width of a log-normal in which every record acts, its expected variance e^(``total`` + ``offset``) per standard deviation held, at each of ``widths`` in this order:
    [rounds, stretches], after a fifth of the rounds. And the effects' means there, and the noise."""
    count = len(products.gram)
    effect, noise, found = np.zeros(count), products.square / products.people, []
    for at, width in enumerate(widths):
        law, slopes, total_means = (np.full(count, 1.0 - 1e-12), total - 0.5 * width**2 + offset, width, np.full(count, -60.0)), [], np.zeros(count)
        for turn in range(rounds):
            parts, means, noise = swept(products, law, effect, noise, 0, sweeps, seed + 1000 * (at * rounds + turn), pool)
            if turn >= rounds // 5:
                slopes.append([(own[:, 2] - width**2 * own[:, 1]).mean(axis=0).sum() for own in parts])
                total_means += means
        found.append({"width": width, "slopes": np.array(slopes), "means": total_means / len(slopes), "noise": noise})
    return found


def between_widths(found: list[dict]) -> np.ndarray:
    """[widths, rounds, stretches]: the log evidence at each width less that at the first, from the slopes between them."""
    slopes, at = np.stack([one["slopes"] for one in found]), np.log([one["width"] for one in found])
    steps = 0.5 * (slopes[1:] + slopes[:-1]) * np.diff(at)[:, None, None]
    return np.concatenate([np.zeros_like(slopes[:1]), np.cumsum(steps, axis=0)])


def scatter(values: np.ndarray, axis: int) -> float:
    """The standard error of the sum over the stretches, or of the mean over the rounds."""
    alone = values.mean(axis=0) if axis else values.sum(axis=1)
    return float(np.std(alone, ddof=1) * (np.sqrt(alone.size) if axis else 1.0 / np.sqrt(alone.size)))


def true_law(file: Path, trait: Trait, products: Products) -> Law:
    """``law_test``'s true law of a trait, per standard deviation in the trait's own unit."""
    kept = np.load(file)
    size = kept["scale"] * (trait.slope**2 if str(kept["unit"]) == "liability" else 1.0) / CODES_PER_ALLELE**2 * np.diag(products.gram) / products.people
    middle = np.log(np.maximum(size, 1e-30))
    return np.clip(kept["share"][:, 1], 1e-12, 1.0 - 1e-12), middle, 1e-3, middle - 16.0


def factors(found: dict, count: int) -> tuple[np.ndarray, np.ndarray]:
    """What each column does to the log of the expected variance per unit, and its standard error."""
    acts = 1.0 - 1.0 / (1.0 + np.exp(-found["numbers"][0]))
    ways = np.hstack([np.zeros((count, 4)), acts * np.eye(count), np.eye(count)])
    return ways @ found["numbers"], np.sqrt(np.einsum("ij,jk,ik->i", ways, found["covariance"], ways))


def told(found: dict, names: list[str]) -> dict:
    """The numbers with their standard errors, and what each column does to the expected variance: the factor per unit, with its 95 % interval."""
    numbers, errors, count = found["numbers"], np.sqrt(np.diag(found["covariance"])), len(names)
    row = {name: [round(float(numbers[at]), 2), round(float(errors[at]), 2)] for at, name in enumerate(TRAIT)}
    for name, middle, error, odds, variance, width in zip(names, *factors(found, count), numbers[4:], numbers[4 + count :], found["widths"]):
        interval = np.exp([middle, middle - 1.96 * error, middle + 1.96 * error])
        row[name] = {"factor": [float(f"{value:.3g}") for value in interval], "odds": round(float(odds), 2), "variance": round(float(variance), 2), "width": round(float(width), 2)}
    return row


def columns_of(records: dict[str, np.ndarray], spread: np.ndarray) -> np.ndarray:
    """The columns ``NAMES``, centred; the frequency's is the log of the genotype's variance."""
    found = [np.log(np.maximum(spread, 1e-12)), records["kind"] >= STRUCTURAL, *(records[name] for name in NAMES[2:])]
    return np.stack([values.astype(np.float64) - values.mean() for values in found], axis=1)


def write(path: Path, found: dict, columns: np.ndarray, people: int, diagonal: np.ndarray, label: str, r2: float) -> None:
    """The law as ``law_test`` reads it, in the trait's own unit per allele."""
    chance, middle, width, small = each(found["numbers"], columns)
    at, error = factors(found, columns.shape[1])
    at[0] -= 1.0  # from an effect per standard deviation to one per allele
    ends = [np.where(np.arange(at.size) == 0, value, np.exp(value)) for value in (at - 1.96 * error, at + 1.96 * error)]
    variance = np.exp(np.concatenate([[found["numbers"][3]], found["numbers"][1] + width * SPREAD]))
    scale = np.exp(small - found["numbers"][3]) * CODES_PER_ALLELE**2 * people / np.maximum(diagonal, 1.0) * (diagonal > 0.0)
    write_law(path, np.column_stack([1.0 - chance, chance[:, None] * SHARES]), np.arange(chance.size), variance, scale, "trait", label=label, commit=commit(), seconds=found["seconds"], converged=True, r2_fit=round(r2, 5),
              names=np.array(NAMES), low=ends[0], high=ends[1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("traits", nargs="+")
    parser.add_argument("--take", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--sweeps", type=int, default=40)
    parser.add_argument("--last", type=int, default=100)
    parser.add_argument("--starts", nargs="+", default=["few", "many", "wide"])
    parser.add_argument("--widths", type=float, nargs="+", help="learn nothing: the exact log evidence of log-normals of these widths, there and back, the first one's as zero")
    parser.add_argument("--total", type=float, help="their middle plus half the width squared, placed as the package's prior")
    given = parser.parse_args()
    began = time.perf_counter()
    records, scores, spread = dict(np.load(given.cohort / "records.npz")), np.load(given.cohort / "scores.npz"), np.load(given.cohort / "spreads.npz")["spread"]
    gram, columns = np.load(given.cohort / "gram.npy"), columns_of(records, spread)
    diagonal = np.diag(gram).astype(np.float64)
    held = np.take(np.load(given.cohort / "codes.npy", mmap_mode="r"), np.flatnonzero(~np.load(given.cohort / "people.npz")["training"]), axis=1).astype(np.float32)
    print("READ", gram.shape[0], "records", f"{time.perf_counter() - began:.0f} s", flush=True)
    with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        for name in given.traits:
            trait = Trait(given.cohort, name)
            people = int(trait.training.sum())
            products = Products.of(gram, scores[name], trait.variance * people, people, 1)
            if given.widths:
                print("EXPECTED variance in all", round(float(np.exp(given.total + placed(np.sqrt(spread)))[spread > 0.0].sum()), 4), flush=True)
                for way, ordered in (("there", given.widths), ("back", given.widths[::-1])):
                    found = along_widths(products, given.total, placed(np.sqrt(spread)), ordered, given.rounds, given.sweeps, pool, 11 if way == "there" else 13)
                    evidence = between_widths(found)
                    evidence = evidence - evidence[ordered.index(given.widths[0])]
                    for one, height in zip(found, evidence):
                        print("WIDTH", name, way, json.dumps({
                            "width": one["width"], "middle": round(given.total - 0.5 * one["width"] ** 2, 2), "evidence, error, sampling": [round(value, 1) for value in (float(height.mean(axis=0).sum()), scatter(height, 1), scatter(height, 0))],
                            "slope, error, sampling": [round(value, 1) for value in (float(one["slopes"].mean(axis=0).sum()), scatter(one["slopes"], 1), scatter(one["slopes"], 0))],
                            "r2": round(trait.judged(one["means"].astype(np.float32) @ held)[0], 5), "noise": round(one["noise"], 5),
                        }), f"[{time.perf_counter() - began:.0f} s]", flush=True)
                continue
            learned_on = products if given.take == 1 else Products.of(gram, scores[name], trait.variance * people, people, given.take)

            def judged(law: Law) -> list[float]:
                """r2 and ``lost`` of two chains together, and the r2 of each."""
                means = [means_of(products, law, given.last, 7_000_000 * copy, pool) for copy in (1, 2)]
                together, *alone = (trait.judged(mean.astype(np.float32) @ held) for mean in (0.5 * (means[0] + means[1]), *means))
                return [round(value, 5) for value in (*together, *(one[0] for one in alone))]

            truth = judged(true_law(given.cohort / "laws" / f"{name}.true.npz", trait, products))
            print("TRUE", name, json.dumps({"r2, lost, chains": truth, "noise": round(trait.noise, 5)}), f"[{time.perf_counter() - began:.0f} s]", flush=True)
            for begin in given.starts:
                found = learn(learned_on, columns, begin, given.rounds, given.sweeps, pool, 11)
                own = judged(each(found["numbers"], columns))
                write(given.out / f"{name}.{begin}.npz", found, columns, people, diagonal, f"samples, start {begin}" + (f", one in {given.take}" if given.take > 1 else ""), own[0])
                print("LEARNED", name, begin, json.dumps({"r2, lost, chains": own, "less the truth": round(own[0] - truth[0], 5), "seconds": found["seconds"], **told(found, list(NAMES)), "way": found["way"]}),
                      f"[{time.perf_counter() - began:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
