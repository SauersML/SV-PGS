"""Is what a law loses in prediction the law's own loss, or that of the package's approximate posterior? The package's effects and the exact posterior's means under the same law and noise, on the same people, judged by one r2.

    python -m benchmarks.averages.same_people COHORT TRAIT OUT FIT-solution.npz... [--source FOLDER]

COHORT is a folder of ``law_test``'s with its products. A FIT is what ``prior_regions fit`` keeps of the package's fit under a given law: the law, record by record, the noise and the effects, with the r2 it found itself in FIT.json
beside it, which has to come out again here. With --source, the cohort that both were made from, the people, covariates and trait are compared too. The exact means come from ``law_test``'s sampler, whose chains start from no effects; for a
log-normal also from ``learn_law``'s, which learns the noise and starts from no effects and from the package's. OUT gets every chain's means. "noiseless" is the r2 of endlessly long chains, from the products of different chains' scores."""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.averages import learn_law
from benchmarks.compare_commits import score_beyond
from benchmarks.law_test import SWEEPS, Law, Trait, partners_of, posterior_mean, write_law
from benchmarks.simulate import CODES_PER_ALLELE

GROUPS = 50
"""Of the people outside the fit, left out one at a time for the errors."""


def r2_of(scores: np.ndarray, truth: np.ndarray) -> float:
    """That of the chains' mean."""
    score = scores.mean(axis=0)
    return float((score @ truth) ** 2 / ((score @ score) * (truth @ truth)))


def noiseless(scores: np.ndarray, truth: np.ndarray) -> float:
    """That of the chains' common part: two chains' errors have nothing to do with each other."""
    count, products = len(scores), scores @ scores.T
    common = (products.sum() - np.trace(products)) / (count * (count - 1))
    return float((scores.mean(axis=0) @ truth) ** 2 / (common * (truth @ truth)))


def less(first: np.ndarray, second: np.ndarray, truth: np.ndarray) -> list[float]:
    """The r2 of the first less that of the second, and its error from leaving out one group of people after the other."""
    group = np.arange(truth.size) % GROUPS
    without = np.array([r2_of(first[:, group != one], truth[group != one]) - r2_of(second[:, group != one], truth[group != one]) for one in range(GROUPS)])
    return [round(r2_of(first, truth) - r2_of(second, truth), 5), round(float(np.sqrt((GROUPS - 1) * np.square(without - without.mean()).mean())), 5)]


def same(cohort: Path, source: Path, name: str) -> None:
    mine, theirs = np.load(cohort / "people.npz"), np.load(source / "people.npz")
    own, first = np.load(cohort / "traits.npz"), np.load(source / "traits.npz")
    genetic = "genetic" if name == "quantitative" else f"genetic_{name}"
    equal = {
        "training": np.array_equal(mine["training"], theirs["training"]), "covariates": np.array_equal(mine["covariates"], theirs["covariates"]),
        "trait": np.array_equal(own[name], first[name]), "genetic value": np.allclose(own[f"slope_{name}"] * own[f"genetic_{name}"], first[genetic], rtol=1e-6),
    }
    print("SAME", name, json.dumps(equal | {"in the fit": int(mine["training"].sum()), "outside": int((~mine["training"]).sum())}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("trait")
    parser.add_argument("out", type=Path)
    parser.add_argument("fits", nargs="+", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--sweeps", type=int, default=SWEEPS)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=100, help="of learn_law's sampler, ten sweeps each")
    given = parser.parse_args()
    began = time.perf_counter()
    given.out.mkdir(parents=True, exist_ok=True)
    if given.source:
        same(given.cohort, given.source, given.trait)
    trait, products = Trait(given.cohort, given.trait), np.load(given.cohort / "scores.npz")[given.trait]
    gram, spread, people = np.load(given.cohort / "gram.npy"), np.load(given.cohort / "spreads.npz")["spread"], int(trait.training.sum())
    partners, bounds = partners_of(gram)
    regions = learn_law.Products.of(gram, products, trait.variance * people, people, 1)
    offset = learn_law.offsets(gram, spread, learn_law.spread_of(gram, people))
    held = np.take(np.load(given.cohort / "codes.npy", mmap_mode="r"), np.flatnonzero(~trait.training), axis=1).astype(np.float32)
    print("READ", gram.shape[0], "records", f"[{time.perf_counter() - began:.0f} s]", flush=True)

    def scored(effects: np.ndarray) -> np.ndarray:
        """[solutions, people outside the fit], from effects per code."""
        return np.stack([score_beyond(trait.covariates, one.astype(np.float32) @ held) for one in effects]).astype(np.float64)

    with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        for path in given.fits:
            name, kept = path.stem.removesuffix("-solution"), np.load(path)
            found, rows, scales = json.loads(path.with_name(f"{path.stem.removesuffix('-solution')}.json").read_text()), kept["store_rows"], kept["signed_scales"]
            kind, scale, package = np.zeros(len(gram), dtype=np.int64), np.zeros(len(gram)), np.zeros((2, len(gram)))
            kind[rows], scale[rows] = kept["class_index"], np.exp(kept["log_scale"]) / np.square(scales / CODES_PER_ALLELE)
            package[:, rows] = np.stack([kept["mean"], kept["mean_averaged"]]) / scales
            share, law_file, noise = np.exp(kept["log_density"]), given.out / f"{given.trait}.{name}.law.npz", float(kept["noise"])
            write_law(law_file, share / share.sum(axis=1, keepdims=True), kind, np.exp(kept["nodes"]), scale, "trait", label=name)
            law = Law(law_file, None, 1.0)
            first, averaged = (scored(one[None]) for one in package)
            row = {"package, first solution": r2_of(first, trait.truth), "package, averaged": r2_of(averaged, trait.truth), "as the fit said": [found["r2_single"], found["r2"]], "noise": noise,
                   "expected variance": float(law.expected @ spread), "records": int(rows.size)}
            print("PACKAGE", given.trait, name, json.dumps(row), flush=True)
            if max(abs(row["package, first solution"] - found["r2_single"]), abs(row["package, averaged"] - found["r2"])) > 5e-4:
                raise ValueError(f"{name}: the package's own r2 doesn't come out again, so these aren't the same people, trait or records")
            exact = np.stack(list(pool.map(lambda chain: posterior_mean(gram, products, noise, law, partners, bounds, given.sweeps, 100 + 2 * chain), range(given.chains)))) / CODES_PER_ALLELE
            sets = {"exact": exact}
            if name.startswith("normal-"):
                place, width = name.removeprefix("normal-").rsplit("-", 1)
                own = learn_law.log_normal(float(place), float(width), offset)
                for label, start in (("second program, from nothing", np.zeros(len(gram))), ("second program, from the package's", package[0])):
                    sets[label] = np.stack([learn_law.means_of(regions, [own], given.rounds, 7_000_000 * copy, pool, start) for copy in (1, 2)])
            np.savez(given.out / f"{given.trait}.{name}.means.npz", package=package, **{label: means.astype(np.float32) for label, means in sets.items()})
            for label, means in sets.items():
                scores = scored(means)
                print("MEANS", given.trait, name, label, json.dumps({
                    "r2": round(r2_of(scores, trait.truth), 5), "each chain": [round(r2_of(one[None], trait.truth), 5) for one in scores], "noiseless": round(noiseless(scores, trait.truth), 5),
                    "slope": round(float(scores.mean(axis=0) @ trait.truth / np.square(scores.mean(axis=0)).sum()), 3),
                    "less the package, averaged, and error": less(scores, averaged, trait.truth), "less its first solution": less(scores, first, trait.truth),
                }), f"[{time.perf_counter() - began:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
