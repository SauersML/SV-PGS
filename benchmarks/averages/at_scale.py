"""The package's whole fit of a measured trait at real size: seconds and memory of every read, r2 after each of the sampler's, and whether the intervals hold.

    python -m benchmarks.averages.at_scale FOLDER WORK TRAIT LAW [--first 96] [--chains 32] [--burn 2] [--reads 8] [--people N]

FOLDER is a cohort as ``prior_regions`` reads it. LAW is ``learned``, as in any fit, or a start of ``effect_law``: then the law is held there, at the level that the learner would begin with and without
a slope for any column, and as many reads as learn a law go before the sampler. ``--first``, how many pieces of the genome a law begins on (from all at once where that is more than half of them), ``--chains``,
``--burn`` and ``--reads`` take the place of the package's numbers.

``LAW``: the numbers with which the rounds with the whole genome begin, those that are learned, and each column's factor in an effect's expected variance, with its 95 % interval.
``READ`` is one read of the genotypes: how many ``chains`` and ``pieces`` moved, the seconds in all and in each part, and for the sampler's ``spread between chains``, the variance of a person's score
from chain to chain, the mean over the people in the fit. ``r2`` is with the genetic value of the people outside the fit, beyond the covariates; ``each read`` is that of endlessly many chains.
``half the chains`` is what fewer of them for fewer reads would have: after so many reads left out + so many kept, the mean over the two halves.
``interval``: the share of those people whose genetic value is in the 90 % interval of their states' scores. 64 free states of the right posterior hold .87."""
from __future__ import annotations

import argparse
import json
import os
import resource
import time
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from benchmarks import prior_regions
from benchmarks.averages.learn_on_genotypes import begun
from benchmarks.averages.same_people import noiseless, r2_of
from benchmarks.judge import beyond, score_beyond
from benchmarks.law_test import commit
from sv_pgs import effect_law, law_learning, learned_fit, piece_chains, posterior_chains, stage2_wiring
from sv_pgs.full_data_fit import FullDataFit
from sv_pgs.piece_chains import PieceChains, _drawn, _OneSet
from sv_pgs.trait_data import moment_starts
from sv_pgs.visits import SUMS

LEARNED = "learned"
_PARTS = ("products", "draws", "residuals")


def peak() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9, 1)


class WatchedSet(_OneSet):
    """The package's set of the one fit whose chains move here."""

    def _sweep_those(self, *arguments: Any) -> None:
        seconds = self._fits[0].seconds
        began, others = time.perf_counter(), seconds["draws"] + seconds["residuals"]
        super()._sweep_those(*arguments)
        seconds["products"] += time.perf_counter() - began - (seconds["draws"] + seconds["residuals"] - others)

    def _move_by(self, *arguments: Any) -> np.ndarray:
        began, curvature = time.perf_counter(), super()._move_by(*arguments)
        self._fits[0].seconds["residuals"] += time.perf_counter() - began
        return curvature


class Watched(PieceChains):
    """The package's chains, with the seconds in each part of a read. ``means``: of the chains made last, every counted read's own means [2, members], one for each half of the chains."""

    means: list[np.ndarray] = []

    def __init__(self, *arguments: Any, **options: Any) -> None:
        super().__init__(*arguments, **options)
        self.seconds, self._summed, Watched.means = dict.fromkeys(_PARTS, 0.0), np.zeros(()), []

    @staticmethod
    def drawn(fits: list[Any], *arguments: Any) -> tuple[np.ndarray, ...]:
        """The package's ``_drawn``: one trait is fitted here, so one fit's chains move."""
        (own,), began = fits, time.perf_counter()
        found = _drawn(fits, *arguments)
        own.seconds["draws"] += time.perf_counter() - began
        return found

    def restart(self) -> None:
        super().restart()
        self._summed = np.zeros(())

    def begin(self, noise: np.ndarray, pieces: Any = None, gather: Any = None) -> None:
        self._start, self._then, self._adds_up = time.perf_counter(), dict(self.seconds), gather is None
        super().begin(noise, pieces, gather)

    def end(self) -> np.ndarray:
        residuals = super().end()
        row = {
            "chains": self.model_count, "pieces": len(self._moving), "seconds": round(time.perf_counter() - self._start, 1),
            **{part: round(value - self._then[part], 1) for part, value in self.seconds.items()}, "load": round(os.getloadavg()[0]), "peak_gb": peak(),
        }
        if self._adds_up:
            summed = self.sums[:, SUMS.index("mean")] / (self._passes * np.bincount(self._sets))[:, None]
            Watched.means.append((summed - self._summed).astype(np.float32))
            self._summed = summed
            row["spread between chains"] = round(float(residuals.var(axis=0, ddof=1).mean()), 6)
        print("READ", json.dumps(row), flush=True)
        return residuals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("trait")
    parser.add_argument("law", choices=(LEARNED, "few", "many", "wide"))
    for name in ("chains", "burn", "reads"):
        parser.add_argument(f"--{name}", type=int, default=getattr(posterior_chains, name.upper()))
    parser.add_argument("--first", type=int, default=law_learning.FIRST)
    parser.add_argument("--people", type=int)
    given = parser.parse_args()
    began, fit, learn, parts = time.perf_counter(), learned_fit.fit_from_samples, partial(law_learning.learn, first=given.first), list[tuple[int, int]]()
    clock = lambda: {"at": round(time.perf_counter() - began), "peak_gb": peak()}

    def watched(gaussian: Any, statistics: Any, own: Any, places: np.ndarray, law: Any, columns: effect_law.OwnColumns, scale: np.ndarray, **options: Any) -> FullDataFit:
        moment, = moment_starts(own, np.zeros(own.ties.member_count), gaussian.training_counts)
        level = moment.mean_variance / float(np.exp(scale[places]).mean())  # ``law_learning.learn``'s
        print("WHOLE", json.dumps({"commit": commit(), "records": int(places.size), "people": int(problem.training.size), "outside": int(problem.test.size),
                                   "processors": len(os.sched_getaffinity(0)), "law": given.law, "level": level, "noise": float(moment.noise), **clock()}), flush=True)
        if given.law != LEARNED:
            held = effect_law.nodes_of(effect_law.start(given.law, level, 0), np.zeros((scale.size, 0)), scale)
            options["given"] = lambda *_records: held
        found = fit(gaussian, statistics, own, places, law, columns, scale, **options)
        print("FIT", json.dumps(clock()), flush=True)
        return found

    def learnt(*arguments: Any, **options: Any) -> law_learning.Learned:
        found = learn(*arguments, **options)
        parts.extend(found.laws[0]["parts"])
        return found

    def sampled(*arguments: Any) -> posterior_chains.Posterior:
        print("BEFORE THE SAMPLER", json.dumps(clock()), flush=True)
        here, found = time.perf_counter(), posterior_chains.sample_further(*arguments, burn=given.burn)
        print("SAMPLED", json.dumps({"chains": given.chains, "left out": given.burn, "kept": given.reads, "seconds": round(time.perf_counter() - here, 1), **clock()}), flush=True)
        return found

    with (
        prior_regions.Problem.open(given.folder, given.work, given.trait, given.people) as problem,
        patch.multiple(posterior_chains, CHAINS=given.chains, READS=given.reads), patch.object(law_learning, "learn", learnt), patch.object(law_learning, "PieceChains", Watched), patch.object(piece_chains, "_drawn", Watched.drawn), patch.object(piece_chains, "_OneSet", WatchedSet),
        patch.object(learned_fit, "sample_further", sampled), patch.object(stage2_wiring, "fit_from_samples", watched),
    ):
        fitted = problem.fitted(prior_regions.SEED)
        scoring, terms = fitted.scoring[0], fitted.certificate
        print("CERTIFICATE", json.dumps({name: float(getattr(terms, name)[0]) for name in ("law_apart", "law_evidence", "law_drift", "chains_error")} | {"settled": bool(terms.prior_settled[0]), "parts": parts} | clock()), flush=True)
        if parts:
            law = fitted.hyperparameters[0]
            for start, by_round, numbers, factors in zip(law.starts, law.by_round, law.numbers, law.factors, strict=True):
                print("LAW", start, json.dumps({
                    "begun": begun(by_round, parts, law.columns), "learned": begun(numbers[None], parts[:1], law.columns), "factors": dict(zip(law.columns, np.round(np.exp(factors), 3).tolist(), strict=True)),
                }), flush=True)
        rows, scales, effects_of = scoring.store_rows, scoring.signed_scales, partial(scoring.posterior_draws.tile)
        means = np.stack(Watched.means)
        reads, halves, members = means.shape
        if members != rows.size:
            raise ValueError(f"the chains have {members} records and the score {rows.size}")
        scores = np.zeros((reads * halves + 1 + scoring.posterior_draws.draw_count, problem.test.size))
        for part, codes in prior_regions.codes_of(problem.store, rows, problem.test):
            effects = np.concatenate([means.reshape(-1, members)[:, part], scoring.coefficients[None, part], effects_of(part.start, min(part.stop, members)).T]).astype(np.float32) / scales[part]
            scores += effects @ (codes.astype(np.float32) - np.float32(prior_regions.ZERO_CODE))
        covariates = problem.covariates[problem.test]
        truth, scores = beyond(covariates, problem.genetic[problem.test]), np.stack([score_beyond(covariates, score) for score in scores])
        chains, (low, high) = scores[: reads * halves].reshape(reads, halves, -1), np.quantile(scores[reads * halves + 1 :], (0.05, 0.95), axis=0)
        plans = [(left, kept) for left in range(3) for kept in (1, 2, 4, 8) if left + kept <= reads]
        print("R2", json.dumps({
            "sampled": round(r2_of(scores[reads * halves][None], truth), 5), "endless chains": round(noiseless(chains[given.burn :].mean(axis=0), truth), 5),
            "each read": [round(noiseless(read, truth), 4) for read in chains], "half the chains": {
                f"{left} + {kept}": round(float(np.mean([r2_of(own[None], truth) for own in chains[left : left + kept].mean(axis=0)])), 5) for left, kept in plans
            }, "interval": round(float(np.mean((truth >= low) & (truth <= high))), 4),
        } | clock()), flush=True)


if __name__ == "__main__":
    main()
