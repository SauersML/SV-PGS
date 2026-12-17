"""stretches.py OUT FOLDER=TRAIT ...: an exact posterior inside stretches of neighbouring records, each given the other stretches' means, against the exact
posterior of all records, by the stretch's size, the sweeps in a visit and the rounds over all stretches. The law and the noise are the true ones.

Every way is judged by its distance from the exact means (|X d|^2 / noise in training), its correlation with the exact score in the people outside, and r2."""
from __future__ import annotations

import json
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmarks.law_test import CODES_PER_ALLELE, Law, Trait, partners_of, posterior_mean, score_beyond
from benchmarks.factorised import Problem, by_place, times, weighed

ROUNDS = (1, 2, 3, 5, 8, 12, 20)


def visited(problem: Problem, size: int, sweeps: int, seed: int) -> list[np.ndarray]:
    """The means after each round, every stretch in turn given the others' newest means."""
    count, law = problem.square.size, problem.law
    places = [slice(start, min(start + size, count)) for start in range(0, count, size)]
    parts = [(problem.gram[place, place].copy(), SimpleNamespace(share=law.share, variance=law.variance, scale=law.scale[place], kind=law.kind[place])) for place in places]
    links, mean, field, rounds = [partners_of(gram) for gram, _law_there in parts], np.zeros(count), problem.score.copy(), []
    for step in range(ROUNDS[-1]):
        for index, (place, (gram, there), swaps) in enumerate(zip(places, parts, links, strict=True)):
            new = posterior_mean(gram, field[place] + gram @ mean[place], problem.noise, there, *swaps, sweeps, seed + 2 * (step * len(places) + index)) / CODES_PER_ALLELE
            field -= (new - mean[place]).astype(np.float32) @ problem.gram[place]
            mean[place] = new
        rounds.append(mean.copy())
    return rounds


def one(folder: Path, name: str, out: Path) -> None:
    trait, began, kept = Trait(folder, name), time.perf_counter(), {}
    gram = np.load(folder / "gram.npy")
    problem = Problem(gram, np.load(folder / "scores.npz")[name], trait.noise, Law(folder / "laws" / f"{name}.true.npz", trait.cases, trait.slope))
    held = np.take(np.load(folder / "codes.npy", mmap_mode="r"), np.flatnonzero(~trait.training), axis=1).astype(np.float32) / CODES_PER_ALLELE
    links = partners_of(gram)

    def scored(mean: np.ndarray) -> np.ndarray:
        return (mean * CODES_PER_ALLELE).astype(np.float32) @ held

    def told(way: str, mean: np.ndarray, **more: object) -> None:
        kept[way] = mean
        apart, exact = mean - kept["exact"], score_beyond(trait.covariates, scored(kept["exact"]))
        score = scored(mean)
        row = {"trait": name, "way": way, "r2": round(trait.judged(score)[0], 5), "from_exact": round(float(apart @ times(gram, apart)) / problem.noise, 4),
               "with_exact": round(float(np.corrcoef(score_beyond(trait.covariates, score), exact)[0, 1]), 5), **more, "seconds": round(time.perf_counter() - began)}
        print("ROW", json.dumps(row), flush=True)

    rng = np.random.default_rng(1)
    with ThreadPoolExecutor(8) as pool:
        chains = list(pool.map(lambda chain: posterior_mean(gram, problem.score, problem.noise, problem.law, *links, 1_500, 2 * chain) / CODES_PER_ALLELE, range(8)))
        told("exact", np.mean(chains, axis=0))
        told("exact, chains 0 to 3 alone", np.mean(chains[:4], axis=0))
        found = sorted(pool.map(lambda order: problem.solution(order, np.zeros(len(gram))), [rng.permutation(len(gram)) for _order in range(16)]), key=lambda found: -found["bound"])
        means = np.array([one["mean"] for one in found])
        told("factorised, highest of 16", means[0])
        told("factorised, average of 16 with places of 512", by_place(problem, found, weighed(np.array([one["bound"] for one in found]), means @ times(gram, means.T) / problem.noise), 512)[0])
        ways = [(size, sweeps) for size in (256, 512, 1_024) for sweeps in (40, 200)]
        for (size, sweeps), rounds in zip(ways, pool.map(lambda way: visited(problem, *way, 10_000), ways), strict=True):
            for count in ROUNDS:
                told(f"stretches of {size}, {sweeps} sweeps, {count} rounds", np.mean(rounds[count // 3 : count], axis=0), size=size, sweeps=sweeps, rounds=count)
    np.savez(out / f"{name}_stretches.npz", names=np.array(list(kept)), means=np.array(list(kept.values()), dtype=np.float32))


bad = 0
for pair in sys.argv[2:]:
    folder, name = pair.split("=")
    if not (Path(folder) / "gram.npy").exists() or not (Path(folder) / "laws" / f"{name}.true.npz").exists():
        print(f"MISSING {name}", flush=True)
        bad = 1
        continue
    one(Path(folder), name, Path(sys.argv[1]))
print(f"most memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)
sys.exit(bad)
