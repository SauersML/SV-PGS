"""What the search over orders and the sampler inside the package cost in one fit of a large trait, and what each gives.

    python -m benchmarks.averages.cost COHORT STORE PEOPLE TRAIT...

``COHORT`` is a folder of ``law_test``'s, ``STORE`` its genotypes as a store. ``PEOPLE`` of its training people are fitted, everybody outside training judges."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from benchmarks.averages import problems
from benchmarks.law_test import Trait, commit, pieces
from benchmarks.simulate import CODES_PER_ALLELE


def main() -> None:
    from sv_pgs import stage2_wiring
    from sv_pgs.compute_budget import detect_compute_budget
    from sv_pgs.config import TraitType
    from sv_pgs.dosage_store import DosageStore
    from sv_pgs.fit_model import DRAW_COUNT

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("people", type=int)
    parser.add_argument("traits", nargs="+")
    asked = parser.parse_args()
    codes, covariates = np.load(asked.cohort / "codes.npy", mmap_mode="r"), np.load(asked.cohort / "people.npz")["covariates"]
    for name in asked.traits:
        trait, kept = Trait(asked.cohort, name), {}
        training, held = np.flatnonzero(trait.training)[: asked.people], np.flatnonzero(~trait.training)
        search, scoring = problems._watched(kept, True)
        began = time.perf_counter()
        with DosageStore.open(asked.store) as store, tempfile.TemporaryDirectory(prefix="cost_", ignore_cleanup_errors=True) as place, search, scoring:
            fit = stage2_wiring.fit_models(
                store=store, store_columns=training, covariates=np.column_stack([np.ones(training.size), covariates[training]]),
                covariate_columns=np.ones((1, 1 + covariates.shape[1]), dtype=bool), targets=trait.values[training][:, None], training=np.ones((training.size, 1), dtype=bool),
                trait_types=[TraitType.QUANTITATIVE if trait.cases is None else TraitType.BINARY], log_variance_offset=None, budget=detect_compute_budget(), work_dir=Path(place), seed=0,
                draw_count=DRAW_COUNT, mode_orders=None,
            )
        seconds, inside, (law,) = time.perf_counter() - began, kept["inside"], kept["scoring"]
        ways = {
            "package": np.asarray(kept["mixture"].mean[:, 0]), "first solution": kept["first"]["mean"], "sampler in the package": inside["mean"],
            "the same without the correction": inside["uncorrected"],
        }
        rows, means = np.asarray(law.store_rows), np.stack(list(ways.values()))
        if rows.size != means.shape[1]:
            raise ValueError("the scored records are not the fit's members")
        scores = np.zeros((len(ways), held.size))
        for piece in pieces(rows.size):
            scores += (means[:, piece] / law.signed_scales[piece]) @ (np.take(codes[rows[piece]], held, axis=1).astype(np.float64) - CODES_PER_ALLELE)
        print("COST " + json.dumps({
            "trait": name, "commit": commit(), "people": int(training.size), "records": int(rows.size), "processors": len(os.sched_getaffinity(0)),
            "seconds with both": round(seconds, 1), "search": round(kept["search"], 1), "solutions": int(kept["mixture"].counts[0]), "converged": bool(fit.certificate.outer_criterion_met[0]),
            "sampler": {part: round(inside[part], 1) for part in ("seconds", "sampling", "correction")} | {"reads": inside["reads"] + 1},
            "r2": {way: round(trait.judged(score)[0], 5) for way, score in zip(ways, scores)},
        }), flush=True)


if __name__ == "__main__":
    main()
