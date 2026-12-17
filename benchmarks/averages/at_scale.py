"""The package's sampler (``posterior_chains``) in a fit of real size with the law held fixed: seconds and memory of each part, r2 after every read, and whether the intervals hold.

    python -m benchmarks.averages.at_scale FOLDER WORK TRAIT WIDTH HERITABILITY [--chains 32] [--burn 2] [--reads 8] [--people N]

FOLDER is a cohort as ``prior_regions`` reads it. The law is one log-normal of WIDTH for all records, placed so that it expects HERITABILITY in all. All else is the package's own fit of a measured
trait, up to its solution under that law and from there with its chains. ``--chains``, ``--burn`` and ``--reads`` take the place of the package's numbers.

``spread between chains`` is the variance of a person's score from chain to chain after a read, the mean over the people in the fit: it starts at nothing, for all chains begin at the solution, and once
it stands still their states can carry intervals. ``r2`` is with the genetic value of the people outside the fit, beyond the covariates; ``each read`` is that of endlessly many chains. ``interval``: the
share of those people whose genetic value is in the 90 % interval of their states' scores. 64 free states of the right posterior hold .87."""
from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from benchmarks import prior_regions
from benchmarks.averages.same_people import noiseless, r2_of
from benchmarks.compare_commits import beyond, score_beyond
from benchmarks.law_test import commit
from sv_pgs import full_data_fit, posterior_chains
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


class Watched(PieceChains):
    """The package's chains, with the seconds in each part of a read and every read's own means [2, members], one for each half of the chains."""

    def __init__(self, *arguments: Any, **options: Any) -> None:
        super().__init__(*arguments, **options)
        self.seconds, self.means, self._since, self._sum = dict.fromkeys(("products", "draws", "residuals"), 0.0), list[np.ndarray](), 0, np.zeros(())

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

    def restart(self) -> None:
        super().restart()
        self._since, self._sum = 0, np.zeros(())

    def read(self, noise: np.ndarray) -> np.ndarray:
        before, began = dict(self.seconds), time.perf_counter()
        residuals = super().read(noise)
        seconds, self._since = time.perf_counter() - began, self._since + 1
        whole = self.averages()[:, SUMS.index("mean")] * self._since
        self.means.append((whole - self._sum).astype(np.float32))
        self._sum = whole
        print("READ", json.dumps({
            "read": len(self.means), "seconds": round(seconds, 1), **{part: round(value - before[part], 1) for part, value in self.seconds.items()},
            "spread between chains": round(float(residuals.var(axis=0, ddof=1).mean()), 6), "load": round(os.getloadavg()[0]), "peak_gb": peak(),
        }), flush=True)
        return residuals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("trait")
    parser.add_argument("width", type=float)
    parser.add_argument("heritability", type=float)
    for name in ("chains", "burn", "reads"):
        parser.add_argument(f"--{name}", type=int, default=getattr(posterior_chains, name.upper()))
    parser.add_argument("--people", type=int)
    given = parser.parse_args()
    given.work.mkdir(parents=True, exist_ok=True)
    began, made, sample, found = time.perf_counter(), posterior_chains.chains_from, full_data_fit.sample_posterior, {}
    clock = lambda: round(time.perf_counter() - began)

    def watched(*arguments: Any) -> PieceChains:
        found["chains"] = made(*arguments, kind=Watched)
        return found["chains"]

    def sampled(*arguments: Any) -> posterior_chains.Posterior:
        print("SOLUTION", json.dumps({"at": clock(), "peak_gb": peak()}), flush=True)
        here, found["posterior"] = time.perf_counter(), sample(*arguments)
        print("SAMPLED", json.dumps({"chains": given.chains, "left out": given.burn, "kept": given.reads, "seconds": round(time.perf_counter() - here, 1), "at": clock(), "peak_gb": peak()}), flush=True)
        return found["posterior"]

    with prior_regions.Problem.open(given.folder, given.work, given.trait, given.people) as problem:
        whole = prior_regions.whole_prior(problem, prior_regions.SEED)
        law, place = expecting(whole.prior, given.width, given.heritability)
        print("WHOLE", json.dumps({"commit": commit(), "records": int(whole.rows.size), "people": int(problem.training.size), "outside": int(problem.test.size), "processors": len(os.sched_getaffinity(0)),
                                   "place": round(place, 2), "width": given.width, "at": clock(), "peak_gb": peak()}), flush=True)
        solution = given.work / f"{given.trait}-{given.width}-{given.heritability}-{given.people}-solution.npz"
        with (
            patch.multiple(posterior_chains, CHAINS=given.chains, BURN=given.burn, READS=given.reads, chains_from=watched),
            patch.object(full_data_fit, "sample_posterior", sampled),
        ):
            row = prior_regions.solved(problem, whole, law, full_data_fit.MODE_ORDERS, prior_regions.SEED, solution)
        print("FIT", json.dumps(row | {"at": clock(), "peak_gb": peak()}), flush=True)
        with np.load(solution) as own:
            rows, scales, first, averaged = own["store_rows"], own["signed_scales"], own["mean"], own["mean_averaged"]
        states, means = found["posterior"].draws, np.stack(found["chains"].means)
        reads, halves, members = means.shape
        scores = np.zeros((reads * halves + 2 + states.shape[1], problem.test.size))
        for part, codes in prior_regions.codes_of(problem.store, rows, problem.test):
            effects = np.concatenate([means.reshape(-1, members)[:, part], first[None, part], averaged[None, part], np.asarray(states[part]).T]).astype(np.float32) / scales[part]
            scores += effects @ (codes.astype(np.float32) - np.float32(prior_regions.ZERO_CODE))
        covariates = problem.covariates[problem.test]
        truth, scores = beyond(covariates, problem.genetic[problem.test]), np.stack([score_beyond(covariates, score) for score in scores])
        chains, (low, high) = scores[: reads * halves].reshape(reads, halves, -1), np.quantile(scores[reads * halves + 2 :], (0.05, 0.95), axis=0)
        print("R2", json.dumps({
            "first solution": round(r2_of(scores[reads * halves][None], truth), 5), "sampled": round(r2_of(scores[reads * halves + 1][None], truth), 5),
            "endless chains": round(noiseless(chains[given.burn :].mean(axis=0), truth), 5), "each read": [round(noiseless(read, truth), 4) for read in chains],
            "interval": round(float(np.mean((truth >= low) & (truth <= high))), 4),
        }), flush=True)


if __name__ == "__main__":
    main()
