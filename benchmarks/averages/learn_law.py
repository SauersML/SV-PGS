"""A law of the effects learned from samples of them, with no bound: steps along the exact log evidence's slope, on regions of a large cohort.

    python -m benchmarks.averages.learn_law COHORT OUT [--data all alone clean] [--take 1] [--rounds 60] [--sweeps 40] [--starts few many main]

The regions are those that ``law_slopes regions`` wrote. A record acts with chance p and its effect then has a variance per standard deviation that is log-normal; otherwise its variance is one
small number. Four numbers say this for the trait: p, the middle and the width of the log-normal, and the small variance. Every column of the records (frequency, classes, annotations)
has two more: what it adds to the log odds of acting and to the log variance.

A round continues a Gibbs chain of the effects in every region with the law held and gives the slope of the exact log evidence in all numbers: each record's own part is its conditional mean, given the
effects of the others. The slopes of pieces of the regions scatter, and the sum of their products is the information about the numbers. Products of one half of a chain with the other half leave the sampling
error out of it. A step is Newton's with this information. Each column's two numbers have a normal prior around 0 whose width is fitted anew in every round from the local quadratic, so a
column is never switched off for good, and none that explains nothing keeps an effect. In the second half of the rounds the steps shrink and the numbers are averaged.

With the learned law held, longer chains in all regions give the effects' means and the score of the people outside the fit."""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.averages.law_slopes import Region, beyond, columns_of, read_regions, true_law
from sv_pgs.compiled import compiled

SPREAD = np.arange(-3.0, 3.01, 0.5)
"""The nodes of the log-normal, in its widths."""
SHARES = np.exp(-0.5 * SPREAD**2) / np.exp(-0.5 * SPREAD**2).sum()
PIECES = 6
"""Of a region, whose slopes make the information."""
TRAIT = ("log odds of acting", "log variance", "log width", "log small variance")
PRIOR_SPREAD = np.array([2.5, 3.0, 0.7, 3.0])
WIDTHS = np.exp(np.linspace(np.log(0.01), np.log(4.0), 25))
"""Of a column's prior."""


@compiled(nogil=True, error_model="numpy")
def sampled(gram, products, omega, chance, middle, width, small, pairs, effect, sweeps, burn, seed):
    """``law_slopes.sampled`` for this form of law: the mean effects, and for every record in each half of the sweeps the mean of: acting or not, less the chance; the slopes in the log
    variance, in the width and in the small variance."""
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
                    exact[i] -= gram[j, i] * effect[j]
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
            step, row = np.float32(new - effect[j]), gram[j]
            effect[j] = new
            for i in range(count):
                field[i] -= row[i] * step
        for _proposal in range(count // 4 if pairs.shape[0] else 0):
            at = np.random.randint(pairs.shape[0])
            j, k = pairs[at, 0], pairs[at, 1]
            scale, sign = np.sqrt(omega[k] / omega[j]), 1.0 if gram[j, k] > 0 else -1.0
            new_j, new_k = sign * effect[k] * scale, sign * effect[j] / scale
            step_j, step_k = new_j - effect[j], new_k - effect[k]
            change = field[j] * step_j + field[k] * step_k - 0.5 * (omega[j] * step_j**2 + 2.0 * gram[j, k] * step_j * step_k + omega[k] * step_k**2)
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
                    field[i] -= gram[j, i] * np.float32(step_j) + gram[k, i] * np.float32(step_k)
    return mean / kept, 2.0 * slopes / kept


def each(numbers: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """The records' chances, middles, width and small variances."""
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


def level(regions: list[Region]) -> float:
    """The mean variance of an effect per standard deviation from the products' squares alone."""
    above, links = 0.0, 0.0
    for region in regions:
        above += float((region.products**2 / region.omega - 1.0).sum())
        links += float((np.square(region.gram, dtype=np.float64).sum(axis=1) / region.omega).sum())
    return max(above / links, 1e-3 / sum(region.omega.sum() for region in regions))


def start(name: str, mean: float, columns: int) -> np.ndarray:
    chance, width = {"few": (0.003, 1.0), "many": (0.2, 1.0), "main": (0.95, 4.2)}[name]
    first = np.array([np.log(chance / (1.0 - chance)), np.log(mean / chance) - 0.5 * width**2, np.log(width), np.log(0.05 * mean)])
    return np.concatenate([first, np.zeros(2 * columns)])


def learn(regions: list[Region], columns: np.ndarray, name: str, rounds: int, sweeps: int, pool: ThreadPoolExecutor, seed: int) -> dict:
    """The numbers, their covariance and the way there."""
    began, own, count = time.perf_counter(), [columns[region.rows] for region in regions], columns.shape[1]
    numbers = start(name, level(regions), count)
    centre = np.concatenate([[np.log(0.01 / 0.99), numbers[1], 0.0, numbers[3]], np.zeros(2 * count)])
    base, spread, effects = PRIOR_SPREAD**-2.0, np.full(count, 1.0), [np.zeros(region.rows.size) for region in regions]
    matrix, late, exact, way = None, [], [], []
    for turn in range(rounds):
        def one(at: int) -> np.ndarray:
            region = regions[at]
            chance, middle, width, small = each(numbers, own[at])
            burn = sweeps if turn == 0 else sweeps // 8
            return slopes_of(sampled(region.gram, region.products, region.omega, chance, middle, width, small, region.pairs, effects[at], burn + sweeps, burn, seed + 1000 * turn + at)[1], own[at])

        slopes = list(pool.map(one, range(len(regions))))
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
            way.append({"round": turn, "promised": round(gain, 2), "numbers": np.round(numbers[:4], 2).tolist()})
    return {"numbers": np.mean(late, axis=0), "covariance": np.linalg.inv(np.mean(exact, axis=0) + np.diag(prior)), "widths": spread, "way": way, "seconds": round(time.perf_counter() - began, 1)}


def told(found: dict, names: list[str]) -> dict:
    """The numbers with their standard errors, and what each column does to the expected variance: the factor per unit, with its 95 % interval."""
    numbers, errors, count = found["numbers"], np.sqrt(np.diag(found["covariance"])), len(names)
    acts = 1.0 - 1.0 / (1.0 + np.exp(-numbers[0]))
    row = {name: [round(float(numbers[at]), 2), round(float(errors[at]), 2)] for at, name in enumerate(TRAIT)}
    for at, name in enumerate(names):
        way = np.zeros(numbers.size)
        way[4 + at], way[4 + count + at] = acts, 1.0
        middle, error = float(way @ numbers), float(np.sqrt(way @ found["covariance"] @ way))
        row[name] = {"factor": [round(float(np.exp(value)), 2) for value in (middle, middle - 1.96 * error, middle + 1.96 * error)], "odds": round(float(numbers[4 + at]), 2), "variance": round(float(numbers[4 + count + at]), 2), "width": round(float(found["widths"][at]), 2)}
    return row


def judged(regions: list[Region], people, law: tuple[np.ndarray, np.ndarray, float, np.ndarray], sweeps: int, pool: ThreadPoolExecutor) -> tuple[float, ...]:
    """The r2 that the effects' means under ``law`` have outside the fit: of two chains together, and of each."""
    chance, middle, width, small = law

    def one(work: tuple[int, int]) -> np.ndarray:
        region, rows = regions[work[1]], regions[work[1]].rows
        seed = 7_000_000 + 1000 * work[0] + work[1]
        return sampled(region.gram, region.products, region.omega, chance[rows], middle[rows], width, small[rows], region.pairs, np.zeros(rows.size), sweeps, sweeps // 5, seed)[0] @ region.held_out

    parts = list(pool.map(one, [(copy, at) for copy in (0, 1) for at in range(len(regions))]))
    scores = [beyond(people["basis"], sum(parts[copy * len(regions) :][: len(regions)])) for copy in (0, 1)]
    return tuple(round(float(np.corrcoef(score, people["genetic"])[0, 1] ** 2), 4) for score in (scores[0] + scores[1], *scores))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", nargs="+", choices=("all", "alone", "clean"), default=["all"], help="as in law_slopes")
    parser.add_argument("--take", type=int, nargs="+", default=[1])
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--sweeps", type=int, default=40)
    parser.add_argument("--last", type=int, default=1500)
    parser.add_argument("--starts", nargs="+", default=["few", "many", "main"])
    given = parser.parse_args()
    began = time.perf_counter()
    records, people = dict(np.load(given.cohort / "records.npz")), np.load(given.out / "people.npz")
    named = columns_of(records)
    names, columns = list(named), np.stack(list(named.values()), axis=1)
    chance, variance = true_law(records, np.load(given.out / "records.npz")["deviation"], float(people["scale"]))
    size = np.log(np.maximum(variance, 1e-30))
    truth = np.clip(chance, 1e-12, 1.0 - 1e-12), size, 1e-3, size - 16.0
    with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        for data in given.data:
            regions = read_regions(records, given.out, data, 1, pool)
            print("TRUE", data, json.dumps({"r2": judged(regions, people, truth, given.last, pool)}), f"[{time.perf_counter() - began:.0f} s]", flush=True)
            for take in given.take:
                for name in given.starts:
                    found = learn(regions[take // 2 :: take], columns, name, given.rounds, given.sweeps, pool, 11)
                    law = each(found["numbers"], columns)
                    expected = law[0] * np.exp(law[1]) * float(SHARES @ np.exp(law[2] * SPREAD)) + (1.0 - law[0]) * np.exp(law[3])
                    print("LEARNED", data, json.dumps({
                        "from one in": take, "start": name, "r2": judged(regions, people, law, given.last, pool), "seconds": found["seconds"], "variance": round(float(expected.sum()), 4),
                        "acting": round(float(law[0].sum())), **told(found, names), "way": found["way"],
                    }), f"[{time.perf_counter() - began:.0f} s]", flush=True)
    print("DONE", f"{time.perf_counter() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
