"""Many measured traits' effects at a fit's real size, the law held, sampled as the package does it on one card: seconds, memory and r2.

    python -m benchmarks.averages.on_card COHORT STORE [--traits 100] [--start wide] [--kept 8] [--seed 11]

COHORT is a folder of ``panel_cohort`` and STORE its genotypes; the traits are the measured ones of ``learn_on_card``. Each keeps the law that the package begins to learn from at a START, at the level
that Stage 0 gives the trait and with no column's slope, and all are sampled side by side (``law_learning.under``). On processors a fit with a ``given`` law begins with the same reads.

``r2`` is with the genetic value of the people outside the fit, beyond the covariates, and ``endless`` that of endlessly many such chains. The ``--kept`` reads are cut into four parts. If the parts
still rise, or their halves differ, the chains had not arrived."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.averages.learn_on_card import scores_of, traits_of
from benchmarks.averages.learn_on_genotypes import (
    Engine,
    columns_of,
    on_genotypes,
    opened,
    peak,
)
from benchmarks.averages.same_people import noiseless, r2_of
from benchmarks.judge import beyond, score_beyond
from benchmarks.law_test import commit
from benchmarks.prior_regions import SEED
from sv_pgs import effect_law, law_learning
from sv_pgs.side_by_side import side_by_side

PARTS = 4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("--start", default="wide")
    for name, number in (("traits", 100), ("kept", 8), ("seed", 11)):
        parser.add_argument(f"--{name}", type=int, default=number)
    given = parser.parse_args()
    if given.kept % PARTS or not given.kept:
        parser.error(f"--kept is a multiple of {PARTS}")
    began = time.perf_counter()
    names, values, genetic = traits_of(given.cohort, given.traits)

    def work(engine: Engine) -> None:
        base, source, levels = columns_of(problem, engine, [])[2], engine.trait.gaussian.source, np.zeros(given.traits)
        cupy, means, seconds = source.array_module, np.empty((given.traits, PARTS, 2, base.size), dtype=np.float32), np.zeros((given.traits, 2))

        def sampled(trait: int, seat: Any) -> None:
            own = engine.trait_of(trait, seat)
            levels[trait] = own.expected / np.exp(base[own.own]).mean()  # as ``law_learning.learn`` has it
            chains = law_learning.under(own, effect_law.nodes_of(effect_law.start(given.start, levels[trait], 0), np.zeros((base.size, 0)), base), seed=given.seed)
            seconds[trait, 0] = chains.seconds
            for part in range(PARTS):
                means[trait, part] = law_learning.averaged(chains, 0, given.kept // PARTS)[0]
            seconds[trait, 1] = chains.seconds - seconds[trait, 0]

        print("READY", json.dumps({
            "commit": commit(), "card": cupy.cuda.runtime.getDeviceProperties(0)["name"].decode(), "records": base.size, "people": engine.people, "outside": problem.test.size, "traits": given.traits,
            "start": given.start, "seconds before the chains": round(time.perf_counter() - began, 1), "peak_gb": peak(),
        }), flush=True)
        here = time.perf_counter()
        side_by_side(source, range(given.traits), given.traits, sampled)
        free, whole = cupy.cuda.runtime.memGetInfo()
        first, counted = seconds.max(axis=0)
        print("SAMPLED", json.dumps({
            "seconds": round(time.perf_counter() - here, 1), "of it the reads before": round(first, 1), "a read that counts": round(counted / given.kept, 2),
            "levels": levels[:5].tolist(), "card_gb": round((whole - free) / 1e9, 1), "peak_gb": peak(),
        }), flush=True)
        scores, covariates = scores_of(cupy, problem, engine, means.reshape(-1, base.size)).reshape(given.traits, PARTS, 2, -1), problem.covariates[problem.test]
        for trait, name in enumerate(names):
            truth, own = beyond(covariates, genetic[trait, problem.test]), np.stack([[score_beyond(covariates, half) for half in part] for part in scores[trait]])
            print("R2", name, json.dumps({
                "r2": round(r2_of(own.mean(axis=0), truth), 5), "endless": round(noiseless(own.mean(axis=0), truth), 5), "endless in each part": [round(noiseless(part, truth), 5) for part in own],
                "each half of the reads": [round(r2_of(half.mean(axis=0), truth), 5) for half in np.split(own, 2)],
            }), flush=True)
        print("END", json.dumps({"seconds": round(time.perf_counter() - began), "peak_gb": peak()}), flush=True)

    with opened(given.cohort, given.store, names[0]) as problem:
        on_genotypes(problem, SEED, work, values, on_card=True)


if __name__ == "__main__":
    main()
