"""The sampler inside the package in a fit of real size with the law held fixed: seconds and memory of each part, and r2 after every read, beside the average over orders in the same fit.

    python -m benchmarks.averages.at_scale FOLDER WORK TRAIT WIDTH HERITABILITY [--burn 2] [--kept 8] [--chains 8] [--inner 10] [--orders 16] [--people N]

FOLDER is a cohort as ``prior_regions`` reads it. The law is one log-normal of WIDTH for all records, placed so that it expects HERITABILITY in all. The fit is the package's own, up to its
solution under that law; there the chains begin (``in_package.Chains``), and after them the package averages over ``--orders`` orders as usual.

After every read a file in WORK holds the chains, their residuals and what the reads have given so far. Started again with the same arguments, a run fits up to the solution and then goes on from
there. ``r2`` is with the genetic value of the people outside the fit, beyond the covariates."""
from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks import prior_regions
from benchmarks.averages import in_package
from benchmarks.averages.same_people import noiseless, r2_of
from benchmarks.compare_commits import beyond, score_beyond
from benchmarks.law_test import commit
from benchmarks.prior_study.arms import replaced
from sv_pgs import full_data_fit
from sv_pgs.scale_mixture import (
    MixtureHyperparameters,
    ScaleMixturePrior,
    log_normal_hyperparameters,
    prior_second_moment,
)


def peak() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9, 1)


def expecting(prior: ScaleMixturePrior, width: float, variance: float) -> tuple[MixtureHyperparameters, float]:
    """The log-normal of ``width`` whose effects explain ``variance`` in all, and its place."""
    place = np.log(variance / prior.class_index.size) - 0.5 * width**2
    for _turn in range(20):
        found = log_normal_hyperparameters(prior, float(place), width)
        short = float(np.log(variance / prior_second_moment(prior, found).sum()))
        if abs(short) < 1e-3:
            return found, float(place)
        place += short
    raise ValueError(f"no log-normal of width {width} on this lattice expects {variance}")


class Timed(in_package.Chains):
    """The chains, with the seconds in each part of a read."""

    def __init__(self, *arguments: Any) -> None:
        super().__init__(*arguments)
        self.seconds = dict.fromkeys(("products", "draws", "residuals"), 0.0)

    def _sweep_piece(self, number: int, here: slice, genotypes: Any) -> None:
        state, models, began = self._models, np.arange(self.model_count), time.perf_counter()
        products = genotypes.codes.back(self._carried, self._sums)
        effect, node, sums = (np.ascontiguousarray(values[..., here]) for values in (self.effect, self.node, self.sums))
        steps, drawing = np.empty(effect.shape), time.perf_counter()
        in_package.launch(
            in_package._draw, products, genotypes.record, self._signs[here], genotypes.table, *self._links(number, genotypes.table), state.classes[0][here], state.squares[0][here],
            state.log_scale[0][here], state.log_density[0], state.grid[0], float(self._noise[0]), self._inner, self._keys.integers(2**31, size=models.size), effect, node, steps, sums,
        )
        self.effect[..., here], self.node[..., here], self.sums[..., here] = effect, node, sums
        moving = time.perf_counter()
        self._move_by(genotypes, here, models, steps)
        for part, seconds in (("products", drawing - began), ("draws", moving - drawing), ("residuals", time.perf_counter() - moving)):
            self.seconds[part] += seconds


def chained(main: Any, hyperparameters: Any, given: argparse.Namespace, state: Path) -> np.ndarray:
    """Each read's conditional means, of each half of the chains [reads, 2, members], in the order of the fit's members."""
    source, noise = main.gaussian.source, np.repeat(np.asarray(main.noise[:1], dtype=np.float64), given.chains)
    began = time.perf_counter()
    moving = Timed(source, main, main._part({0: hyperparameters}), given.chains, given.inner, 1)
    kept: list[np.ndarray] = []
    if state.exists():
        with np.load(state) as saved:
            moving.effect[:], moving.node[:], moving._models.residuals[:] = saved["effect"], saved["node"], saved["residuals"]
            kept = list(saved["means"])
        moving._keys = np.random.default_rng([1, 3, len(kept)])
    print("CHAINS", json.dumps({"members": int(moving.effect.shape[1]), "nodes": int(moving._models.grid[0].shape[1]), "reads there already": len(kept), "seconds to begin": round(time.perf_counter() - began, 1), "peak_gb": peak()}), flush=True)
    while len(kept) < given.burn + given.kept:
        moving.sums[:], before, began = 0.0, dict(moving.seconds), time.perf_counter()
        source.together(in_package._one_read, (moving, noise))
        seconds, means = time.perf_counter() - began, np.empty((2, moving.effect.shape[1]), dtype=np.float32)
        means[:, main.pieces.members] = np.stack([half.mean(axis=0) for half in np.array_split(moving.sums[:, 0] / given.inner, 2)])
        kept.append(means)
        saving = time.perf_counter()
        np.savez(state.with_suffix(".new.npz"), effect=moving.effect, node=moving.node, residuals=moving._models.residuals, means=np.stack(kept))
        os.replace(state.with_suffix(".new.npz"), state)
        print("READ", json.dumps({"read": len(kept), "seconds": round(seconds, 1), **{part: round(value - before[part], 1) for part, value in moving.seconds.items()},
                                  "saving": round(time.perf_counter() - saving, 1), "peak_gb": peak()}), flush=True)
    return np.stack(kept)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("trait")
    parser.add_argument("width", type=float)
    parser.add_argument("heritability", type=float)
    for name, number in (("burn", 2), ("kept", 8), ("chains", 8), ("inner", 10), ("orders", 16)):
        parser.add_argument(f"--{name}", type=int, default=number)
    parser.add_argument("--people", type=int)
    given = parser.parse_args()
    given.work.mkdir(parents=True, exist_ok=True)
    began, search, found = time.perf_counter(), full_data_fit._mode_mixture, {}
    name = f"{given.trait}-{given.width}-{given.heritability}-{given.people}-{given.chains}x{given.inner}"
    clock = lambda: round(time.perf_counter() - began)

    def searched(fitted: Any, gaussian: Any, statistics: Any, prior: Any, draws: int, room: int, seed: int, hyperparameters: Any, *rest: Any, **options: Any) -> Any:
        if "means" in found:
            return search(fitted, gaussian, statistics, prior, draws, room, seed, hyperparameters, *rest, **options)
        print("SOLUTION", json.dumps({"at": clock(), "peak_gb": peak()}), flush=True)
        here = time.perf_counter()
        found["means"] = chained(fitted, hyperparameters[0], given, given.work / f"{name}-chains.npz")
        found["sampling"], here = time.perf_counter() - here, time.perf_counter()
        print("SAMPLED", json.dumps({"seconds": round(found["sampling"], 1), "at": clock()}), flush=True)
        result = search(fitted, gaussian, statistics, prior, draws, room, seed, hyperparameters, *rest, **options)
        print("ORDERS", json.dumps({"orders": given.orders, "seconds": round(time.perf_counter() - here, 1), "solutions": int(result.counts[0]), "at": clock(), "peak_gb": peak()}), flush=True)
        return result

    with prior_regions.Problem.open(given.folder, given.work, given.trait, given.people) as problem:
        whole = prior_regions.whole_prior(problem, prior_regions.SEED)
        law, place = expecting(whole.prior, given.width, given.heritability)
        print("WHOLE", json.dumps({"commit": commit(), "records": int(whole.rows.size), "people": int(problem.training.size), "outside": int(problem.test.size), "processors": len(os.sched_getaffinity(0)),
                                   "place": round(place, 2), "width": given.width, "at": clock(), "peak_gb": peak()}), flush=True)
        solution = given.work / f"{name}-solution.npz"
        with replaced(full_data_fit, _mode_mixture=searched):
            row = prior_regions.solved(problem, whole, law, given.orders, prior_regions.SEED, solution)
        print("FIT", json.dumps(row | {"at": clock(), "peak_gb": peak()}), flush=True)
        with np.load(solution) as own:
            rows, scales, first, averaged = own["store_rows"], own["signed_scales"], own["mean"], own["mean_averaged"]
        reads, halves, members = found["means"].shape
        effects = np.concatenate([found["means"].reshape(reads * halves, members), first[None], averaged[None]]).astype(np.float32) / scales
        scores = np.zeros((len(effects), problem.test.size))
        for part, codes in prior_regions.codes_of(problem.store, rows, problem.test):
            scores += effects[:, part] @ (codes.astype(np.float32) - np.float32(prior_regions.ZERO_CODE))
        covariates = problem.covariates[problem.test]
        truth, scores = beyond(covariates, problem.genetic[problem.test]), np.stack([score_beyond(covariates, score) for score in scores])
        chains = scores[: reads * halves].reshape(reads, halves, -1)
        print("R2", json.dumps({
            "first solution": round(r2_of(scores[-2:-1], truth), 5), "orders": round(r2_of(scores[-1:], truth), 5), "sampled": round(r2_of(chains[given.burn :].mean(axis=0), truth), 5),
            "endless chains": round(noiseless(chains[given.burn :].mean(axis=0), truth), 5), "each read": [round(noiseless(read, truth), 4) for read in chains],
            "up to each read": [round(r2_of(chains[min(given.burn, read) : read + 1].mean(axis=0), truth), 5) for read in range(reads)],
        }), flush=True)


if __name__ == "__main__":
    main()
