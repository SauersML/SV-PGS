"""factorised.py FOLDER TRAIT OUT.npz [--orders 64]: what a factorised posterior loses against the exact one, the law and the noise being the true ones.

FOLDER is a cohort of ``benchmarks.law_test`` with its products. Everything is computed from X'X and X'y of all its records at once, without the
package's fit, so there are no borders and nothing is learned:

- ``exact``: Gibbs sampling, as ``law_test test``.
- ``factorised``: q = prod_j q_j by coordinate ascent from zero in random orders of the records, and once from the exact means. The highest one, the
  plain average, the average by evidence, and the same with weights for each stretch of records, each stretch beside the average elsewhere.
- ``exact inside``: q = prod_b q_b over stretches of neighbouring records, each q_b exact given the other stretches' means. What it loses is the borders'.
- ``ep``: expectation propagation: one normal law for all effects together, whose variances are matched record by record.
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numba
import numpy as np
from scipy import linalg

from benchmarks.gibbs import _tables
from benchmarks.law_test import CODES_PER_ALLELE, NEGLIGIBLE, Law, Trait, partners_of, posterior_mean

SAME = 0.01
"""Two solutions are one where |X d|^2 / noise is at most this."""


@numba.njit(cache=True, nogil=True, fastmath={"reassoc", "contract"})
def _law(shift, log_weight, conditional, weights):
    """Mean, second moment and log normalizer of one effect."""
    peak = -np.inf
    for k in range(weights.size):
        weights[k] = log_weight[k] + 0.5 * shift * shift * conditional[k]
        peak = max(peak, weights[k])
    total = mean = second = 0.0
    for k in range(weights.size):
        weight = np.exp(weights[k] - peak)
        total += weight
        mean += weight * shift * conditional[k]
        second += weight * (conditional[k] + (shift * conditional[k]) ** 2)
    return mean / total, second / total, peak + np.log(total)


@numba.njit(cache=True, nogil=True, fastmath={"reassoc", "contract"})
def _ascend(gram, field, noise, log_weight, conditional, order, mean, shift, most, enough):
    """Coordinate ascent in place; ``field`` is X'(y - X mean). Ends where one sweep's steps have sum_j G_jj step^2 / noise at most ``enough``."""
    weights = np.empty(log_weight.shape[1])
    seen = mean.copy()
    for sweep in range(most):
        moved = 0.0
        for j in order:
            square = gram[j, j]
            shift[j] = (field[j] + square * seen[j]) / noise
            new = _law(shift[j], log_weight[j], conditional[j], weights)[0]
            moved += square * (new - mean[j]) ** 2 / noise
            mean[j] = new
            step = new - seen[j]
            if square * step * step > 1e-10 * noise:
                for other in range(field.size):
                    field[other] -= gram[j, other] * step
                seen[j] = new
        if moved <= enough:
            return sweep + 1
    return most


@numba.njit(cache=True, nogil=True)
def _moments(shift, log_weight, conditional):
    out, weights = np.empty((3, shift.size)), np.empty(log_weight.shape[1])
    for j in range(shift.size):
        out[0, j], out[1, j], out[2, j] = _law(shift[j], log_weight[j], conditional[j], weights)
    return out


def times(gram: np.ndarray, value: np.ndarray) -> np.ndarray:
    """gram value in double precision, some rows at a time, as the products themselves are in single."""
    return np.concatenate([gram[start : start + 512].astype(np.float64) @ value for start in range(0, len(gram), 512)])


class Problem:
    def __init__(self, gram: np.ndarray, score: np.ndarray, noise: float, law: Law) -> None:
        self.gram, self.score, self.noise, self.law = gram, score.astype(np.float64), noise, law
        self.square = np.diag(gram).astype(np.float64)
        self.variance = np.maximum(law.scale[:, None] * law.variance / CODES_PER_ALLELE**2, NEGLIGIBLE * noise / np.maximum(self.square, 1.0)[:, None])
        self.log_share = np.log(np.maximum(law.share, 1e-300))
        self.log_weight, self.conditional = _tables(gram, noise, self.log_share, law.kind, self.variance)[:2]

    def solution(self, order: np.ndarray, start: np.ndarray) -> dict[str, object]:
        """One fixed point: its means, variances, each record's own part of the bound, and the bound over the null model's."""
        mean, shift = start.copy(), np.zeros(start.size)
        sweeps = _ascend(self.gram, self.score - times(self.gram, mean), self.noise, self.log_weight, self.conditional, order, mean, shift, 5_000, 1e-6)
        mean, second, normalizer = _moments(shift, self.log_weight, self.conditional)
        omega = self.square / self.noise
        own = shift * mean - 0.5 * omega * second - normalizer + 0.5 * omega * (second - mean**2)
        bound = (self.score @ mean - 0.5 * mean @ times(self.gram, mean)) / self.noise - own.sum()
        return {"mean": mean, "own": own, "bound": float(bound), "sweeps": sweeps}


def weighed(evidence: np.ndarray, squares: np.ndarray) -> np.ndarray:
    """exp(evidence) over the solutions, those that are the same counting once."""
    kept: list[int] = []
    for one in np.argsort(-evidence, kind="stable"):
        if all(squares[one, one] + squares[other, other] - 2.0 * squares[one, other] > SAME for other in kept):
            kept.append(int(one))
    weights = np.zeros(evidence.size)
    weights[kept] = np.exp(evidence[kept] - evidence[kept[0]])
    return weights / weights.sum()


def by_place(problem: Problem, found: list[dict], whole: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """The average with weights for each stretch of ``size`` records, every stretch weighed beside the average elsewhere until nothing moves, and how many
    solutions a stretch's weights amount to."""
    first, noise, gram = found[0]["mean"], problem.noise, problem.gram
    moves, own = np.array([one["mean"] - first for one in found]), np.array([one["own"] for one in found])
    places = [slice(start, min(start + size, first.size)) for start in range(0, first.size, size)]
    squares = [moves[:, place] @ (gram[place, place] @ moves[:, place].T) / noise for place in places]
    weights, step = [whole] * len(places), whole @ moves
    field = problem.score - times(gram, first + step)
    for _turn in range(500):
        most = 0.0
        for index, place in enumerate(places):
            beside = field[place] + gram[place, place] @ step[place]
            evidence = moves[:, place] @ beside / noise - 0.5 * np.diag(squares[index]) - (own[:, place] - own[0, place]).sum(axis=1)
            new = weighed(evidence, squares[index])
            change = new @ moves[:, place] - step[place]
            most = max(most, float(np.abs(new - weights[index]).max()))
            field -= change.astype(np.float32) @ gram[place]
            step[place] += change
            weights[index] = new
        if most < 1e-4:
            break
    return first + step, float(np.mean([1.0 / np.square(weight).sum() for weight in weights]))


def exact_inside(problem: Problem, size: int, rounds: int, sweeps: int, seed: int) -> np.ndarray:
    """The means where every stretch of ``size`` records has its exact posterior given the other stretches' means; averaged over the later rounds."""
    count, law = problem.square.size, problem.law
    places = [slice(start, min(start + size, count)) for start in range(0, count, size)]
    parts = [(problem.gram[place, place].copy(), SimpleNamespace(share=law.share, variance=law.variance, scale=law.scale[place], kind=law.kind[place])) for place in places]
    links = [partners_of(gram) for gram, _law_there in parts]
    mean, total, field = np.zeros(count), np.zeros(count), problem.score.copy()
    for step in range(rounds):
        for index, (place, (gram, there), swaps) in enumerate(zip(places, parts, links, strict=True)):
            new = posterior_mean(gram, field[place] + gram @ mean[place], problem.noise, there, *swaps, sweeps, seed + 2 * (step * len(places) + index)) / CODES_PER_ALLELE
            field -= (new - mean[place]).astype(np.float32) @ problem.gram[place]
            mean[place] = new
        if step >= rounds // 3:
            total += mean
    return total / (rounds - rounds // 3)


def ep(problem: Problem, rounds: int = 80, part: float = 0.5) -> tuple[np.ndarray, int, float]:
    """Expectation propagation; the means, the rounds and the last round's largest move in posterior standard deviations."""
    variance, share, noise = problem.variance, problem.law.share[problem.law.kind], problem.noise
    expected = np.maximum((share * variance).sum(axis=1), 1e-300)
    floor, precision, pull, before, moved = 0.01 / variance.max(axis=1), 1.0 / expected, np.zeros(expected.size), np.zeros(expected.size), np.inf
    log_share = problem.log_share[problem.law.kind]
    for step in range(rounds):
        width = 1.0 / np.sqrt(precision)
        core = problem.gram * (width[:, None] / noise)
        core *= width[None, :]
        core = np.asarray(core, dtype=np.float64, order="F")
        core[np.diag_indices_from(core)] += 1.0
        lower = linalg.cholesky(core, lower=True, overwrite_a=True, check_finite=False)
        mean = width * linalg.cho_solve((lower, True), width * (problem.score / noise + pull), check_finite=False)
        inverse, _info = linalg.lapack.dtrtri(lower, lower=1, overwrite_c=1)
        spread = np.square(width) * np.einsum("ij,ij->j", np.tril(inverse), np.tril(inverse))
        moved = float(np.max(np.abs(mean - before) / np.sqrt(spread)))
        before = mean
        if moved < 1e-3:
            break
        cavity = np.maximum(1.0 / spread - precision, 1e-12 / spread)
        shift = mean / spread - pull
        found, second, _normalizer = _moments(shift, np.ascontiguousarray(log_share - 0.5 * np.log1p(variance * cavity[:, None])), np.ascontiguousarray(variance / (1.0 + variance * cavity[:, None])))
        own = np.maximum(second - found**2, 1e-300)
        new = np.maximum(1.0 / own - cavity, floor)
        # The mean is matched also where the precision is held at its floor.
        toward = found * (cavity + new) - shift
        precision, pull = np.exp((1.0 - part) * np.log(precision) + part * np.log(new)), (1.0 - part) * pull + part * toward
    return before, step + 1, moved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("trait")
    parser.add_argument("out", type=Path)
    parser.add_argument("--orders", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    asked = parser.parse_args()
    folder, trait, began = asked.folder, Trait(asked.folder, asked.trait), time.perf_counter()
    gram = np.load(folder / "gram.npy")
    law = Law(folder / "laws" / f"{asked.trait}.true.npz", trait.cases, trait.slope)
    problem = Problem(gram, np.load(folder / "scores.npz")[asked.trait], trait.noise, law)
    held = np.take(np.load(folder / "codes.npy", mmap_mode="r"), np.flatnonzero(~trait.training), axis=1).astype(np.float32) / CODES_PER_ALLELE
    links, kept = partners_of(gram), {}

    def told(name: str, mean: np.ndarray, **more: object) -> None:
        kept[name] = mean
        apart = mean - kept["exact"]
        row = {"trait": asked.trait, "way": name, "r2": round(trait.judged((mean * CODES_PER_ALLELE).astype(np.float32) @ held)[0], 5),
               "from_exact": round(float(apart @ times(gram, apart)) / problem.noise, 3), **more, "seconds": round(time.perf_counter() - began)}
        print("ROW", json.dumps(row), flush=True)

    rng = np.random.default_rng(1)
    orders = [rng.permutation(len(gram)) for _order in range(asked.orders)]
    with ThreadPoolExecutor(asked.workers) as pool:
        chains = list(pool.map(lambda chain: posterior_mean(gram, problem.score, problem.noise, law, *links, 1_000, 2 * chain) / CODES_PER_ALLELE, range(4)))
        exact = np.mean(chains, axis=0)
        told("exact", exact)
        for index, chain in enumerate(chains):
            told(f"exact, chain {index}", chain)
        found = list(pool.map(lambda order: problem.solution(order, np.zeros(len(gram))), orders))
        near = problem.solution(np.arange(len(gram)), exact)
    for index, one in enumerate(found):
        told(f"factorised, order {index}", one["mean"], bound=round(one["bound"], 3), sweeps=one["sweeps"])
    told("factorised, from the exact means", near["mean"], bound=round(near["bound"], 3), sweeps=near["sweeps"])
    for count in sorted({min(count, asked.orders) for count in (1, 16, asked.orders)}):
        some = sorted(found[:count], key=lambda one: -one["bound"])
        means = np.array([one["mean"] for one in some])
        whole = weighed(np.array([one["bound"] for one in some]), means @ times(gram, means.T) / problem.noise)
        told(f"factorised, highest of {count}", some[0]["mean"], bound=round(some[0]["bound"], 3))
        told(f"factorised, plain average of {count}", means.mean(axis=0))
        told(f"factorised, by evidence of {count}", whole @ means, solutions=round(1.0 / float(np.square(whole).sum()), 2), largest=round(float(whole.max()), 3))
        for size in (128, 512, 2048):
            mean, solutions = by_place(problem, some, whole, size)
            told(f"factorised, by evidence of {count} in stretches of {size}", mean, solutions=round(solutions, 2))
    with ThreadPoolExecutor(asked.workers) as pool:
        sizes = (16, 128, 512, 2048)
        for size, mean in zip(sizes, pool.map(lambda size: exact_inside(problem, size, 15, 400, 10_000), sizes), strict=True):
            told(f"exact inside stretches of {size}", mean)
    mean, rounds, moved = ep(problem)
    told("ep", mean, rounds=rounds, moved=round(moved, 5))
    asked.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(asked.out, names=np.array(list(kept)), means=np.array(list(kept.values()), dtype=np.float32))
    print(f"most memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
