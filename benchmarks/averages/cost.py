"""How many chains and reads of the genotypes the sampler inside the package needs on a large trait, what they cost beside the package's own average, and what each gives.

    python -m benchmarks.averages.cost COHORT STORE TRAIT... [--chains 8 32] [--reads 16]

``COHORT`` is a folder of ``law_test``'s, ``STORE`` its genotypes as a store. Every way has the law and the noise of the same fit; everybody outside training judges."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.averages import in_package
from benchmarks.averages.same_people import less, noiseless, r2_of
from benchmarks.compare_commits import score_beyond
from benchmarks.law_test import Trait, commit
from sv_pgs import full_data_fit, stage2_wiring
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import DosageStore
from sv_pgs.fit_model import DRAW_COUNT

GROUPS, INNER = 4, 10
"""The chains are kept in so many groups, and go so often over a piece at each read."""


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
        trait, kept, seconds, ways = Trait(asked.cohort, name), {}, {}, {}
        training = np.flatnonzero(trait.training)
        search, average, scoring = full_data_fit._mode_mixture, full_data_fit._average_priors, stage2_wiring.scoring_models

        def searched(main, *arguments, **options):
            law = arguments[6][0]
            ways["the fit's one solution"] = main.mean[:, :1].T.copy()
            for chains in asked.chains:
                trace = in_package.Trace(main, law, chains, GROUPS, INNER, asked.reads, chains)
                kept[f"{chains} chains, seconds a read"] = [round(value, 2) for value in trace.seconds]
                every, late = [slice(own, own + 1) for own in range(GROUPS)], asked.reads // 2
                ways[f"{chains} chains, last {late} of {asked.reads} reads"] = np.stack([trace.means(own, slice(late, None)) for own in every])
                for before, after in ((0, 1), (0, 2), (1, 1), (1, 2), (2, 2), (2, 4), (4, 4), (2, 8), (4, 8)):
                    if before + after <= asked.reads:
                        ways[f"{chains} chains, {before} + {after} reads"] = np.stack([trace.means(own, slice(before, before + after)) for own in every])
                for before, after in ((1, 1), (2, 2), (2, 8)):
                    if before + after <= asked.reads:
                        found, kept["correction, seconds"] = trace.corrected(slice(None), slice(before, before + after))
                        ways[f"{chains} chains, {before} + {after} reads, corrected"] = found[None]
            began = time.perf_counter()
            result = search(main, *arguments, **options)
            seconds["orders"], ways["average over orders"] = time.perf_counter() - began, result.mean[:, :1].T.copy()
            return result

        def averaged(*arguments, **options):
            began = time.perf_counter()
            result = average(*arguments, **options)
            seconds["priors"] = time.perf_counter() - began
            return result

        def scored(*arguments, **options):
            kept["scoring"] = scoring(*arguments, **options)
            return kept["scoring"]

        began = time.perf_counter()
        with (
            DosageStore.open(asked.store) as store, tempfile.TemporaryDirectory(prefix="cost_", ignore_cleanup_errors=True) as place, patch.object(full_data_fit, "_mode_mixture", searched),
            patch.object(full_data_fit, "_average_priors", averaged), patch.object(stage2_wiring, "scoring_models", scored),
        ):
            fit = stage2_wiring.fit_models(
                store=store, store_columns=training, covariates=np.column_stack([np.ones(training.size), covariates[training]]),
                covariate_columns=np.ones((1, 1 + covariates.shape[1]), dtype=bool), targets=trait.values[training][:, None], training=np.ones((training.size, 1), dtype=bool),
                trait_types=[TraitType.QUANTITATIVE if trait.cases is None else TraitType.BINARY], log_variance_offset=None, budget=detect_compute_budget(), work_dir=Path(place), seed=0,
                draw_count=DRAW_COUNT, mode_orders=None,
            )
        (law,) = kept.pop("scoring")
        ways["the package"], rows = law.coefficients[None], np.asarray(law.store_rows)
        print("COST", json.dumps({
            "trait": name, "commit": commit(), "people": int(training.size), "records": int(rows.size), "processors": len(os.sched_getaffinity(0)), "whole, with the chains": round(time.perf_counter() - began, 1),
            "seconds": {part: round(value, 1) for part, value in seconds.items()}, "solutions": int(fit.certificate.mixture_components[0]), "converged": bool(fit.certificate.outer_criterion_met[0]), **kept,
        }), flush=True)
        package = None
        for way, means in [("the package", ways.pop("the package")), *ways.items()]:
            effects = np.zeros((len(means), len(held)), dtype=np.float32)
            effects[:, rows] = means / law.signed_scales
            scores = np.stack([score_beyond(trait.covariates, one @ held) for one in effects]).astype(np.float64)
            package = scores if package is None else package
            print("WAY", name, way, json.dumps({
                "r2": round(r2_of(scores, trait.truth), 5), "noiseless": round(noiseless(scores, trait.truth), 5) if len(scores) > 1 else None, "less the package, and error": less(scores, package, trait.truth),
            }), flush=True)


if __name__ == "__main__":
    main()
