"""How many chains and reads of the genotypes the package's sampler (``posterior_chains``) needs on a large trait, what they cost, and what each gives.

    python -m benchmarks.averages.cost COHORT STORE TRAIT... [--chains 8 32] [--reads 16]

``COHORT`` is a folder of ``law_test``'s, ``STORE`` its genotypes as a store. Measured traits only. Every way has the law of the same fit; everybody outside training judges.
The package's sampler also runs with each of ``BESIDE``, as a whole: its seconds, r2 and how many people's genetic values its intervals hold."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from benchmarks.averages.same_people import less, noiseless, r2_of
from benchmarks.compare_commits import score_beyond
from benchmarks.law_test import Trait, commit
from sv_pgs import full_data_fit, posterior_chains, stage2_wiring
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import DosageStore
from sv_pgs.fit_model import DRAW_COUNT
from sv_pgs.piece_chains import SUMS
from sv_pgs.posterior_chains import chains_from, one_read

GROUPS, INNER = 4, 10
"""The chains are kept in so many groups, and go so often over a piece at each read."""

BESIDE = ((64, 2, 2), (16, 2, 4))
"""Chains, reads before the average and reads in it."""
LEVEL = 0.9


class Trace:
    """Every read of ``chains`` chains by itself, averaged over each of ``GROUPS`` groups of them: which chains and which reads are enough can be asked afterwards."""

    def __init__(self, main: Any, model: int, law: Any, chains: int, reads: int, seed: int) -> None:
        moving, noise = chains_from(main, main._part({model: law}), chains, GROUPS, INNER, seed), np.full(chains, float(main.noise[model]))
        self.means, self.seconds = np.empty((reads, GROUPS, moving.effect.shape[1]), dtype=np.float32), []
        for read in range(reads):
            began = time.perf_counter()
            moving.restart()
            main.gaussian.source.together(one_read, (moving, noise))
            self.seconds.append(time.perf_counter() - began)
            self.means[read] = moving.averages()[:, SUMS.index("mean")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("traits", nargs="+")
    parser.add_argument("--chains", type=int, nargs="+", default=[8, 32])
    parser.add_argument("--reads", type=int, default=16)
    asked = parser.parse_args()
    covariates, outside = np.load(asked.cohort / "people.npz")["covariates"], np.flatnonzero(~np.load(asked.cohort / "people.npz")["training"])
    held = np.take(np.load(asked.cohort / "codes.npy", mmap_mode="r"), outside, axis=1).astype(np.float32)
    for name in asked.traits:
        trait, kept, seconds, ways, draws = Trait(asked.cohort, name), {}, {}, {}, {}
        training = np.flatnonzero(trait.training)
        sample, scoring = full_data_fit.sample_posterior, stage2_wiring.scoring_models

        def sampled(main, model, law, into, *arguments):
            ways["the fit's one solution"] = main.mean[:, model][None].copy()
            for chains in asked.chains:
                trace = Trace(main, model, law, chains, asked.reads, chains)
                kept[f"{chains} chains, seconds a read"] = [round(value, 2) for value in trace.seconds]
                late = asked.reads // 2
                for before, after in ((late, asked.reads - late), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2), (2, 4), (4, 4), (2, 8), (4, 8)):
                    if before + after <= asked.reads:
                        ways[f"{chains} chains, {before} + {after} reads"] = trace.means[before : before + after].mean(axis=0, dtype=np.float64)
            own = posterior_chains.CHAINS, posterior_chains.BURN, posterior_chains.READS
            for chains, burn, reads in (*BESIDE, own):
                began = time.perf_counter()
                with patch.multiple(posterior_chains, CHAINS=chains, BURN=burn, READS=reads):
                    result = sample(main, model, law, into if (chains, burn, reads) == own else np.empty_like(into), *arguments)
                way = f"the package with {chains} chains, {burn} + {reads} reads"
                seconds[way], ways[way], draws[way] = time.perf_counter() - began, result.mean[None], result.draws
            return result

        def scored(*arguments, **options):
            kept["scoring"] = scoring(*arguments, **options)
            return kept["scoring"]

        began = time.perf_counter()
        with (
            DosageStore.open(asked.store) as store, tempfile.TemporaryDirectory(prefix="cost_", ignore_cleanup_errors=True) as place, patch.object(full_data_fit, "sample_posterior", sampled),
            patch.object(stage2_wiring, "scoring_models", scored),
        ):
            fit = stage2_wiring.fit_models(
                store=store, store_columns=training, covariates=np.column_stack([np.ones(training.size), covariates[training]]),
                covariate_columns=np.ones((1, 1 + covariates.shape[1]), dtype=bool), targets=trait.values[training][:, None], training=np.ones((training.size, 1), dtype=bool),
                trait_types=[TraitType.QUANTITATIVE], log_variance_offset=None, budget=detect_compute_budget(), work_dir=Path(place), seed=0,
                draw_count=DRAW_COUNT, mode_orders=None,
            )
        (law,) = kept.pop("scoring")
        ways["the package"], rows = law.coefficients[None], np.asarray(law.store_rows)
        print("COST", json.dumps({
            "trait": name, "commit": commit(), "people": int(training.size), "records": int(rows.size), "processors": len(os.sched_getaffinity(0)), "whole, with the chains": round(time.perf_counter() - began, 1),
            "seconds": {part: round(value, 1) for part, value in seconds.items()}, "converged": bool(fit.certificate.outer_criterion_met[0]), **kept,
        }), flush=True)
        package = None
        for way, means in [("the package", ways.pop("the package")), *ways.items()]:
            effects = np.zeros((len(means), len(held)), dtype=np.float32)
            effects[:, rows] = means / law.signed_scales
            scores = np.stack([score_beyond(trait.covariates, one @ held) for one in effects]).astype(np.float64)
            package = scores if package is None else package
            held_by = {}
            if way in draws:
                effects = np.zeros((draws[way].shape[1], len(held)), dtype=np.float32)
                effects[:, rows] = draws[way].T / law.signed_scales
                low, high = np.quantile([score_beyond(trait.covariates, one @ held) for one in effects], [0.5 * (1.0 - LEVEL), 0.5 * (1.0 + LEVEL)], axis=0)
                held_by = {f"{LEVEL:.0%} intervals hold": round(float(np.mean((low <= trait.truth) & (trait.truth <= high))), 4), "seconds": round(seconds[way], 1)}
            print("WAY", name, way, json.dumps({
                "r2": round(r2_of(scores, trait.truth), 5), "noiseless": round(noiseless(scores, trait.truth), 5) if len(scores) > 1 else None, "less the package, and error": less(scores, package, trait.truth), **held_by,
            }), flush=True)


if __name__ == "__main__":
    main()
