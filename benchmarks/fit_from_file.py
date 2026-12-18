"""What a whole fit of measured traits takes with the genotypes in a file, against the same fit with them in memory: seconds, memory, and whether the effects are the same to the bit.

    python -m benchmarks.fit_from_file COHORT STORE WORK [--arms memory:4 file:4] [--trait quantitative]

COHORT and STORE are those of ``panel_cohort``. An arm is a place for the genotypes and a number of traits. All of them have the cohort's genetic value of ``--trait``, and each has the rest of it dealt out
to other people anew, so their laws are alike and none takes the place of another. Every arm is a whole fit in a folder of its own in WORK, one after the other on the same machine. A row has the clock's
seconds of the fit, those a trait, the most GB it held, and whether all its traits have the same effects to the bit as in the arm with the same number of traits in the other place. The package's own log
tells what of it went into reading the genotypes in, which happens once however many traits there are, and how many traits it took at once."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from benchmarks import fitting
from benchmarks.machine import peak_gb
from benchmarks.prior_study.arms import replaced
from sv_pgs import stage2_wiring
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.dosage_store import DosageStore
from sv_pgs.fit_model import fit
from sv_pgs.progress import log

SEED = 20_261_218


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--arms", nargs="+", default=["memory:4", "file:4"])
    parser.add_argument("--trait", default="quantitative")
    given = parser.parse_args()
    arms = [(place, int(count)) for place, count in (arm.split(":") for arm in given.arms)]
    if unknown := {place for place, _count in arms} - {"memory", "file"}:
        parser.error(f"no such place: {', '.join(sorted(unknown))}")
    people, traits = np.load(given.cohort / "people.npz"), np.load(given.cohort / "traits.npz")
    genetic = traits[f"genetic_{given.trait}" if f"genetic_{given.trait}" in traits else "genetic"]
    rest, rng, most = traits[given.trait] - genetic, np.random.default_rng(SEED), max(count for _place, count in arms)
    values = np.column_stack([genetic + rng.permutation(rest) for _trait in range(most)])
    budget, effects = detect_compute_budget(), dict[tuple[str, int], np.ndarray]()
    with DosageStore.open(given.store) as store:
        for number, (place, count) in enumerate(arms):
            log(f"arm {place}:{count} begins")
            peak_gb(start=True)
            request = fitting.request(
                store, people["covariates"], values[:, :count], people["training"], covariate_names=tuple(map(str, people["covariate_names"])), budget=budget,
                work_dir=given.work / f"arm{number}", seed=1,
            )
            began = time.perf_counter()
            with replaced(stage2_wiring, placed=lambda size, *_others, answer=place == "memory": size._replace(on_memory=answer), on_memory=lambda _folder: False):
                model = fit(request)
            seconds = time.perf_counter() - began
            if model is None:
                raise RuntimeError("nothing was fitted")
            effects[place, count] = np.concatenate([own.coefficients for own in model.scoring])
            other = effects.get(("file" if place == "memory" else "memory", count))
            print("FIT", json.dumps({
                "genotypes": place, "traits": count, "seconds": round(seconds, 1), "seconds a trait": round(seconds / count, 1), "peak_gb": round(peak_gb(), 2),
                "converged": int(np.count_nonzero(model.converged)), "failed": len(model.failed), "the same as in the other place": None if other is None else bool(np.array_equal(other, effects[place, count])),
            }), flush=True)


if __name__ == "__main__":
    main()
