"""The sampler inside the package in a fit of real size with the law held fixed: seconds and memory of each part, and r2 after every read, beside the average over orders in the same fit.

    python -m benchmarks.averages.at_scale FOLDER WORK TRAIT WIDTH HERITABILITY [--burn 2] [--kept 8] [--chains 8] [--inner 10] [--orders 16] [--also 8 16] [--people N]

FOLDER is a cohort as ``prior_regions`` reads it. The law is one log-normal of WIDTH for all records, placed so that it expects HERITABILITY in all. The fit is the package's own, up to its
solution under that law; there the chains begin (``piece_chains.PieceChains``), and after them the package averages over ``--orders`` orders as usual.

After every read a file in WORK holds the chains, their residuals and what the reads have given so far. Started again with the same arguments, a run fits up to the solution and then goes on from
there. ``r2`` is with the genetic value of the people outside the fit, beyond the covariates. ``spread between chains`` is the variance of a person's score from chain to chain after that
read, the mean over the people in the fit: it starts at nothing, for all chains begin at the solution, and once it stands still the draws can carry intervals. ``--also``: seconds of whole reads
with other numbers of chains, in the order given. With ``--burn 0 --kept 0`` that is all, and the run ends there."""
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
from sv_pgs.piece_chains import SUMS, PieceChains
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


class Timed(PieceChains):
    """The chains, with the seconds in each part of a read."""

    def __init__(self, *arguments: Any, **options: Any) -> None:
        super().__init__(*arguments, **options)
        self.seconds = dict.fromkeys(("products", "draws", "residuals"), 0.0)

    def _sweep_piece(self, number: int, here: slice, genotypes: Any) -> None:
        began, others = time.perf_counter(), self.seconds["draws"] + self.seconds["residuals"]
        super()._sweep_piece(number, here, genotypes)
        self.seconds["products"] += time.perf_counter() - began - (self.seconds["draws"] + self.seconds["residuals"] - others)

    def _drawn(self, *arguments: Any) -> np.ndarray:
        began, steps = time.perf_counter(), super()._drawn(*arguments)
        self.seconds["draws"] += time.perf_counter() - began
        return steps

    def _move_by(self, *arguments: Any) -> np.ndarray:
        began, curvature = time.perf_counter(), super()._move_by(*arguments)
        self.seconds["residuals"] += time.perf_counter() - began
        return curvature


def chained(main: Any, hyperparameters: Any, given: argparse.Namespace, state: Path) -> np.ndarray:
    """Each read's conditional means, of each half of the chains [reads, 2, members]."""
    source, noise = main.gaussian.source, np.repeat(np.asarray(main.noise[:1], dtype=np.float64), given.chains)
    began = time.perf_counter()
    moving = in_package.chains_from(main, main._part({0: hyperparameters}), given.chains, 2, given.inner, 1, Timed)
    kept: list[np.ndarray] = []
    if state.exists():
        with np.load(state) as saved:
            kept = list(saved["means"])
            moving.go_on(**{name: saved[name] for name in saved if name != "means"})
    print("CHAINS", json.dumps({"members": int(moving.effect.shape[1]), "nodes": int(moving._models.grid[0].shape[1]), "reads there already": len(kept), "seconds to begin": round(time.perf_counter() - began, 1), "peak_gb": peak()}), flush=True)
    while len(kept) < given.burn + given.kept:
        before, began = dict(moving.seconds), time.perf_counter()
        moving.restart()
        source.together(in_package._one_read, (moving, noise))
        seconds, spread = time.perf_counter() - began, float(moving.residuals().var(axis=0, ddof=1).mean())
        kept.append(moving.averages()[:, SUMS.index("mean")].astype(np.float32))
        saving = time.perf_counter()
        np.savez(state.with_suffix(".new.npz"), means=np.stack(kept), **moving.held())
        os.replace(state.with_suffix(".new.npz"), state)
        print("READ", json.dumps({"read": len(kept), "seconds": round(seconds, 1), **{part: round(value - before[part], 1) for part, value in moving.seconds.items()},
                                  "saving": round(time.perf_counter() - saving, 1), "spread between chains": round(spread, 6), "peak_gb": peak()}), flush=True)
    return np.stack(kept)


def timed(main: Any, hyperparameters: Any, given: argparse.Namespace) -> None:
    """Seconds of whole reads with each number of chains in ``--also``, one number after the other. The first of three reads isn't told: it makes what is only made once."""
    for chains in given.also:
        moving, noise = in_package.chains_from(main, main._part({0: hyperparameters}), chains, 1, given.inner, 1, Timed), np.repeat(np.asarray(main.noise[:1], dtype=np.float64), chains)
        for read in range(3):
            before, began = dict(moving.seconds), time.perf_counter()
            main.gaussian.source.together(in_package._one_read, (moving, noise))
            seconds = time.perf_counter() - began
            if read:
                print("ALSO", json.dumps({"chains": chains, "seconds": round(seconds, 1), **{part: round(value - before[part], 1) for part, value in moving.seconds.items()},
                                          "load": round(os.getloadavg()[0]), "peak_gb": peak()}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("trait")
    parser.add_argument("width", type=float)
    parser.add_argument("heritability", type=float)
    for name, number in (("burn", 2), ("kept", 8), ("chains", 8), ("inner", 10), ("orders", 16)):
        parser.add_argument(f"--{name}", type=int, default=number)
    parser.add_argument("--also", type=int, nargs="*", default=[])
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
        if not given.burn + given.kept:
            timed(fitted, hyperparameters[0], given)
            raise SystemExit(0)
        here = time.perf_counter()
        found["means"] = chained(fitted, hyperparameters[0], given, given.work / f"{name}-chains.npz")
        found["sampling"] = time.perf_counter() - here
        print("SAMPLED", json.dumps({"seconds": round(found["sampling"], 1), "at": clock()}), flush=True)
        timed(fitted, hyperparameters[0], given)
        here = time.perf_counter()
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
