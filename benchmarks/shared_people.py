"""Is a correction of the evidence that is summed over LD blocks enough when all records are measured in the same people?

Between distant blocks there is LD by chance, about 1 / n in r^2 for every pair of records, and there are about p^2 pairs:
over a genome the bound's shortfall from them grows like p^2 / 4n. Here all records share their people, at a genome's
ratio of records to people, few enough for the exact posterior. The bound, the bound with its linear response over all
records at once, with the linear response summed over the blocks, and with that sum completed by the chance LD between the
blocks (``free_response``, with the distant pairs' measured mean r^2 in place of 1 / n) each learn the prior, and so does the mean field with that LD inside its sweeps
(``inside_evidence``); the posterior is on all records together each time. The genetic variance in the test people is exactly h2. The noise variance is known, or learned with
the prior on the same evidence; the learned h2 is the effects' share of the learned total variance.

    uv run --with msprime python -m benchmarks.shared_people --seeds 0 1 2 3
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.exact_blocks import ancestry_of, region, standardized
from benchmarks.exact_prior import Problem, learned_prior
from benchmarks.svpgs_method import _fit_one, write_store
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.config import TraitType, VariantClass
from sv_pgs.dosage_store import MAXIMUM_CODE

PEOPLE, TEST_PEOPLE, RATIO = 3_000, 20_000, 0.6
# (regions, records of each, bases of each); without a length the records are independent.
DESIGNS = {"independent": (6, 300, None), "dense": (6, 300, 150_000), "thinned": (18, 100, 1_000_000)}
ARMS = ("bound", "corrected", "finite", "by_part", "free", "inside")


def cohort(design: str, seed: int, most_people: int):
    """Dosages (records x people), every person's ancestry, and every record's region."""
    regions, records, length = DESIGNS[design]
    rng = np.random.default_rng([seed, 11])
    order = rng.permutation(most_people + TEST_PEOPLE)
    if length is None:
        frequency = rng.uniform(0.05, 0.5, regions * records)
        codes = np.array([rng.binomial(2, value, order.size) for value in frequency], dtype=np.uint8)
    else:
        codes = np.concatenate([region(rng, records, length, order)[0] for _region in range(regions)])
    return codes, ancestry_of(order), np.repeat(np.arange(regions), records)


def effective_records(gram: np.ndarray, regions: np.ndarray, people: int) -> float:
    """p^2 over the summed r^2, those between regions taken as 0 and those within less their expectation by chance."""
    within = regions[:, None] == regions[None, :]
    root = np.sqrt(np.diag(gram))
    squares = (gram / root[:, None] / root[None, :]) ** 2 - 1.0 / people
    return regions.size**2 / float(np.sum(squares[within]))


def drawn(design: str, heritability: float, causal: float, seed: int, pool) -> tuple[Problem, dict]:
    """One data set: its problem in Gram space with the noise known, and what else describes it, its codes and its trait included."""
    most = PEOPLE if design != "thinned" else 2 * PEOPLE
    codes, ancestry, regions = cohort(design, seed, most)
    test, _spread = standardized(codes[:, most:], ancestry[most:])
    effective = effective_records(test @ test.T + 1e-9 * np.eye(regions.size), regions, TEST_PEOPLE)
    people = PEOPLE if design != "thinned" else int(np.clip(effective / RATIO, 500, most))
    train, spread = standardized(codes[:, :people], ancestry[:people])
    kept = (spread > 0) & (_spread > 0)
    codes, spread, train, test, regions = codes[kept, :people], spread[kept], train[kept], test[kept], regions[kept]
    count, test_gram = regions.size, test @ test.T / TEST_PEOPLE
    rng = np.random.default_rng([seed, 23, int(1000 * causal), int(1000 * heritability)])
    effects = np.zeros(count)
    chosen = rng.choice(count, max(1, round(causal * count)), replace=False)
    effects[chosen] = rng.normal(size=chosen.size)
    effects *= np.sqrt(heritability / float(effects @ (test_gram @ effects)))
    noise = rng.normal(size=people)
    for group in np.unique(ancestry[:people]):  # the ancestries' means are covariates, projected out of the trait too
        noise[ancestry[:people] == group] -= noise[ancestry[:people] == group].mean()
    trait = effects @ train + np.sqrt(1.0 - heritability) * noise
    problem = Problem.given([train @ train.T], [train @ trait], [np.zeros(count, dtype=np.int64)], 1.0 - heritability, people, pool, [test_gram], effects)
    degrees, root = float(people - np.unique(ancestry[:people]).size), np.sqrt(np.sum(train**2, axis=1))
    distant = float(np.mean(((train @ train.T) / root[:, None] / root[None, :])[regions[:, None] != regions[None, :]] ** 2)) * degrees
    problem.rank = degrees / distant  # chance alone gives 1; what the ancestry means leave makes distant pairs more alike
    problem.parts = [np.flatnonzero(regions == value) for value in np.unique(regions)]
    problem.square, problem.degrees = float(trait @ trait), degrees
    return problem, {"codes": codes, "spread": spread, "ancestry": ancestry[:people], "regions": regions, "trait": trait, "effective": effective, "distant": distant,
                     "column_variance": float(np.mean(np.sum(train**2, axis=1))) / people}


def one(job) -> dict:
    design, heritability, causal, seed, threads, sweeps, steps, learn_noise, arms, earlier = job
    started = time.time()
    with threadpool_limits(1), ThreadPoolExecutor(threads) as pool:
        problem, data = drawn(design, heritability, causal, seed, pool)
        if not learn_noise:
            problem.square = problem.degrees = 0.0
        rows = learned_prior(problem, sweeps, steps, earlier, "two", arms, max(20, sweeps // 20), learn_noise)
    return {"setting": (design, heritability, causal, seed), "records": data["regions"].size, "people": problem.people, "effective_over_people": data["effective"] / problem.people, "distant_r2_times_people": data["distant"],
            "column_variance": data["column_variance"], "seconds": time.time() - started, **rows}


def by_the_package(design: str, heritability: float, causal: float, seed: int) -> dict:
    """The package's own fit on the same people, records and trait: its own prior, noise and mixture of modes, from a store. Its
    effects are taken to the scale of the exact posterior's, so its accuracy is on the same test people."""
    started = time.time()
    with ThreadPoolExecutor(1) as pool:
        problem, data = drawn(design, heritability, causal, seed, pool)
    codes, unit = data["codes"], 1 if design != "independent" else MAXIMUM_CODE // 2
    count, people = codes.shape
    position = data["regions"] * 10_000_000 + 500 * np.arange(count) + 1
    groups = np.unique(data["ancestry"])
    with tempfile.TemporaryDirectory() as scratch:
        with write_store(Path(scratch) / "store", chromosome="chr22", position=position, genetic_position_cm=position / 1e6, reference_length=np.ones(count), alternate_length=np.ones(count),
                         variant_class=np.full(count, list(VariantClass).index(VariantClass.SNV)), annotations={"quality": np.ones(count)}, annotation_legends={},
                         code_rows=lambda rows: np.ascontiguousarray(codes[rows] * unit), sample_count=people) as store:
            (Path(scratch) / "work").mkdir()
            fitted = _fit_one(store, (data["ancestry"][:, None] == groups[1:]).astype(np.float64), [f"group{value}" for value in groups[1:]], data["trait"], TraitType.QUANTITATIVE,
                              Path(scratch) / "work", detect_compute_budget())
    effects = np.zeros(count)
    effects[fitted.store_rows] = fitted.coefficients / fitted.signed_scales * unit * data["spread"][fitted.store_rows]
    return {"setting": (design, heritability, causal, seed), "r2_slope": problem.accuracy(effects), "seconds": time.time() - started}


def values_of(rows: dict, arm: str) -> list[float]:
    """Learned h2, r2 and slope under the exact posterior; r2 and slope of the arm's one solution; and the real over the claimed
    squared error of both. The columns' variance inside the ancestries is below 1, so the prior variances are weighted by it."""
    row = rows[arm]
    if "exact_r2_slope" not in row:
        return [np.nan] * 7
    genetic = row["h2"] * rows["column_variance"]
    return [genetic / (genetic + row["noise"]), *row["exact_r2_slope"], *row.get("own_r2_slope", (np.nan, np.nan)),
            *(row[key][0] / row[key][1] if key in row else np.nan for key in ("error_real_and_claimed", "own_error_real_and_claimed"))]


def line(rows: dict) -> str:
    best = rows["exact"]
    text = [f"SHARED {rows['setting']} {rows['records']} records, {rows['people']} people, effective records over people {rows['effective_over_people']:.2f}, distant r2 times people {rows['distant_r2_times_people']:.3f}, {rows['seconds']:.0f} s"
            + (f" EXACT OPTIMUM NOT REACHED by {best['NOT_THE_OPTIMUM']:.2f}" if "NOT_THE_OPTIMUM" in best else "")]
    for arm in ("exact", *(arm for arm in ARMS if arm in rows), "ridge"):
        row, (h2, accuracy, slope, own, own_slope, error, own_error) = rows[arm], values_of(rows, arm)
        refused = sum(note["priors_without_a_solution"] for note in row.get("from_two_starts", []))
        unsettled = sum(note.get("of_them_unsettled_sweeps", 0) for note in row.get("from_two_starts", []))
        notes = (f", climbed again by {sum(row['climbed_again_by']):.3f} nats" if "climbed_again_by" in row else "") + (f", {refused} trial priors without a solution, {unsettled} of them for sweeps that did not settle" if refused else "") + (f", R NOT POSITIVE DEFINITE in {row['indefinite_pieces']}" if row.get("indefinite_pieces") else "")
        if np.isnan(h2):
            text.append(f"  {arm}: NO SOLUTION{notes}")
            continue
        lost = f", lost {-row['exact_evidence_less_best'][0]:.3f} ({row['exact_evidence_less_best'][1]:.3f})" if "exact_evidence_less_best" in row else ""
        text.append(f"  {arm}: h2 {h2:.4f} noise {row['noise']:.4f}, r2 {accuracy:.4f} slope {slope:.3f}, one solution r2 {own:.4f} slope {own_slope:.3f}, error over claimed {error:.2f} {own_error:.2f}"
                    f"{lost}{notes}{' NOT USABLE' if 'NOT_USABLE' in row else ''}")
    return "\n".join(text)


def table(found: list[dict]) -> str:
    """Per setting and arm the mean over traits and its standard error, and the same for the arm less the exact one and less the
    correction over all records on the same traits, with the largest difference of any trait. Traits where an arm has no
    solution, or its R is not positive definite at its optimum, are counted and left out."""
    text = []

    def shown(label: str, values: np.ndarray) -> str:
        if len(values) < 2:
            return f"{label}fewer than 2 traits"
        return label + ", ".join(f"{mean:.4f} ({error:.4f})" for mean, error in zip(values.mean(axis=0), values.std(axis=0, ddof=1) / np.sqrt(len(values))))

    for setting in dict.fromkeys(rows["setting"][:3] for rows in found):
        traits = [rows for rows in found if rows["setting"][:3] == setting]
        missed = sum("NOT_THE_OPTIMUM" in rows["exact"] for rows in traits)
        text.append(f"TABLE {setting} {len(traits)} traits{f', EXACT OPTIMUM NOT REACHED in {missed}' if missed else ''}: h2, r2, slope under the exact posterior; r2, slope of one solution; "
                    "real over claimed squared error, exact posterior and one solution")
        arms = [arm for arm in ARMS if arm in traits[0]]
        values = {arm: np.array([values_of(rows, arm) for rows in traits]) for arm in ("exact", *arms)}
        solved = {arm: ~np.isnan(values[arm][:, 0]) for arm in values}
        sound = {arm: solved[arm] & np.array([not rows[arm].get("indefinite_pieces") for rows in traits]) for arm in values}
        for arm in values:
            parts = [shown("", values[arm][sound[arm]])]
            for other in ("exact", "corrected") if arm not in ("exact", "bound", "corrected") else () if arm == "exact" else ("exact",):
                apart = (values[arm] - values[other])[sound[arm] & sound[other], :3]
                parts.append(shown(f"less {other} ", apart) + (f", at most {np.abs(apart[:, 0]).max():.4f} in h2 and {np.abs(apart[:, 1]).max():.4f} in r2" if len(apart) else ""))
            if not sound[arm].all():
                parts.append(f"LEFT OUT: {np.sum(~solved[arm])} without a solution, {np.sum(solved[arm] & ~sound[arm])} with R not positive definite")
            text.append(f"  {arm}: " + "; ".join(parts))
    return "\n".join(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--designs", nargs="+", default=list(DESIGNS), choices=list(DESIGNS))
    parser.add_argument("--heritability", type=float, nargs="+", default=[0.2, 0.5])
    parser.add_argument("--causal", type=float, nargs="+", default=[1.0, 0.1, 0.01])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--sweeps", type=int, default=500)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS, help="bound, corrected and by_part are always needed")
    parser.add_argument("--learn-noise", action="store_true")
    parser.add_argument("--results", nargs="+", help="logs of earlier runs: only their traits, from the priors and the exact optimum they found")
    parser.add_argument("--package", action="store_true", help="only the package's own fit of each trait, one after the other")
    parser.add_argument("--threads", type=int, default=4, help="of each data set; the data sets run side by side")
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()
    # Seed by seed, so that a run that ends early holds whole seeds.
    jobs = [(design, heritability, causal, seed, arguments.threads, arguments.sweeps, arguments.steps, arguments.learn_noise, arguments.arms, None)
            for seed in arguments.seeds for design in arguments.designs for heritability in arguments.heritability for causal in arguments.causal]
    if arguments.results:
        earlier = {}
        for path in arguments.results:
            with open(path, encoding="utf-8") as log:
                earlier |= {tuple(row["setting"]): row for row in (json.loads(line[len("PEOPLE "):]) for line in log if line.startswith("PEOPLE ") and line.endswith("\n"))}
        jobs = [(*job[:-1], earlier[job[:4]]) for job in jobs if job[:4] in earlier]
    if arguments.package:
        for job in jobs:
            print("PACKAGE", json.dumps(by_the_package(*job[:4]), default=float), flush=True)
        return
    found = []
    with ProcessPoolExecutor(max(1, arguments.workers // arguments.threads)) as pool:
        for job in as_completed([pool.submit(one, job) for job in jobs]):
            rows = job.result()
            found.append(rows)
            print("PEOPLE", json.dumps(rows, default=float), flush=True)
            print(line(rows), flush=True)
            if len(found) % 4 == 0 or len(found) == len(jobs):
                print(table([rows for rows in found]), flush=True)


if __name__ == "__main__":
    main()
