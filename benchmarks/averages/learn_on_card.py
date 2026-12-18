"""``learn_law``'s laws for many traits at once, learned from the genotypes on one card, and what the effects under them predict.

    python -m benchmarks.averages.learn_on_card COHORT STORE OUT [--traits 100] [--starts few wide] [--chains 4] [--inner 10] [--rounds 65/8] [--burn 2] [--kept 8] [--columns in_exon] [--yes_no]

COHORT is a folder of ``panel_cohort`` and STORE its genotypes; the traits are those of ``on_card``, or with ``--yes_no`` its yes/no traits, whose effects are on the log odds. Each trait is learned by
``law_learning.learn``, as in a fit, all side by side: their chains are columns of the same reads (``card_fits``).

OUT.npz has the numbers of all laws with their quadratic, from which a law can be made for any records with the same columns. ``r2`` is with the genetic value of the people outside the fit, beyond the
covariates, once with the laws held at what was learned and once from the last half of the rounds. The largest effect, per standard deviation, is told for each half of a law's chains: the card's
draws inside a piece take the records' correlations at equal weights, so where a yes/no trait's weights follow ancestry its posterior is only nearly right, and a chain that runs away shows there."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.averages import learn_law
from benchmarks.averages.learn_on_genotypes import (
    Engine,
    columns_of,
    on_genotypes,
    opened,
    peak,
)
from benchmarks.averages.on_card import scores_of, traits_of
from benchmarks.averages.same_people import noiseless, r2_of
from benchmarks.compare_commits import beyond, score_beyond
from benchmarks.law_test import commit
from benchmarks.prior_regions import SEED
from sv_pgs import law_learning
from sv_pgs.side_by_side import side_by_side


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--starts", nargs="+", default=["few", "wide"])
    parser.add_argument("--rounds", type=learn_law.schedule, default=(65, 8), help="ROUNDS, or ROUNDS/SHARE; more follow until a trait has settled")
    for name, number in (("traits", 100), ("chains", 4), ("inner", 10), ("burn", 2), ("kept", 8), ("seed", 11)):
        parser.add_argument(f"--{name}", type=int, default=number)
    parser.add_argument("--columns", nargs="*", default=[])
    parser.add_argument("--yes_no", action="store_true")
    given = parser.parse_args()
    if given.chains < 2 or given.chains % 2:
        parser.error("a start needs an even number of chains, half of them for each half of its slopes")
    if given.rounds[0] // 2 < given.rounds[1]:
        parser.error("the last half of the rounds has to move every piece")
    began = time.perf_counter()
    names, values, genetic = traits_of(given.cohort, given.traits, given.yes_no)
    laws = [(trait, start) for trait in range(given.traits) for start in given.starts]

    def work(engine: Engine) -> None:
        ready, (design, columns, base) = time.perf_counter() - began, columns_of(problem, engine, given.columns)
        source, learnt = engine.main.gaussian.source, dict[int, tuple[law_learning.Learned, np.ndarray]]()
        cupy, (rounds, share) = source.array_module, given.rounds

        def fit(trait: int, seat: Any) -> None:
            found = law_learning.learn(
                engine.main_of(trait, seat), engine.moments[trait], columns, base, labels=engine.values[trait] if given.yes_no else None, starts=given.starts, seed=given.seed, rounds=rounds,
                share=share, chains=given.chains, passes=given.inner,
            )
            found.chains.hold_at([one["numbers"] for one in found.laws])
            learnt[trait] = found, law_learning.averaged(found.chains, given.burn, given.kept)

        print("READY", json.dumps({
            "commit": commit(), "card": cupy.cuda.runtime.getDeviceProperties(0)["name"].decode(), "records": int(engine.rows.size), "people": engine.people, "outside": int(problem.test.size),
            "traits": given.traits, "yes_no": given.yes_no, "starts": given.starts, "chains": given.chains, "inner": given.inner, "columns": design.names, "processors": len(os.sched_getaffinity(0)),
            "seconds before the chains": round(ready, 1), "peak_gb": peak(),
        }), flush=True)
        side_by_side(source, range(given.traits), given.traits, fit)
        free, whole = cupy.cuda.runtime.memGetInfo()
        every, held = zip(*(learnt[trait] for trait in range(given.traits)))
        found = [law for own in every for law in own.laws]
        np.savez(given.out, traits=np.array(names), law=np.array([trait for trait, _start in laws]), start=np.array([start for _trait, start in laws]), columns=np.array(design.names),
                 noise=np.concatenate([own.noise for own in every]),
                 **{name: np.stack([one[name] for one in found]) for name in ("numbers", "matters", "matrix", "linear", "linear_error", "by_round")})
        both = np.concatenate(held), np.concatenate([own.means for own in every])
        scores = np.stack([scores_of(cupy, problem, engine, means.reshape(-1, engine.rows.size)).reshape(len(laws), 2, -1) for means in both])
        covariates = problem.covariates[problem.test]
        for law, (trait, start) in enumerate(laws):
            truth, own = beyond(covariates, genetic[trait, problem.test]), np.stack([[score_beyond(covariates, half) for half in part] for part in scores[:, law]])
            print("LEARNED", names[trait], start, json.dumps({
                "rounds": found[law]["rounds"], "r2": round(r2_of(own[0], truth), 5), "endless": round(noiseless(own[0], truth), 5), "from the last rounds": round(r2_of(own[1], truth), 5),
                "largest effect of each half": np.round(np.abs(both[0][law]).max(axis=1), 4).tolist(), "settled": every[trait].verdict._asdict(), **learn_law.told(found[law], design.names),
            }), flush=True)
        print("END", json.dumps({"seconds": round(time.perf_counter() - began, 1), "learning": found[0]["seconds"], "card_gb": round((whole - free) / 1e9, 1), "peak_gb": peak()}), flush=True)

    with opened(given.cohort, given.store, names[0]) as problem:
        on_genotypes(problem, SEED, work, values, on_card=True)


if __name__ == "__main__":
    main()
