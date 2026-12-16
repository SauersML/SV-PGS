"""Is a correction of the evidence that is summed over LD blocks enough when all records are measured in the same people?

Between distant blocks there is LD by chance, about 1 / n in r^2 for every pair of records, and there are about p^2 pairs:
over a genome the bound's shortfall from them grows like p^2 / 4n. Here all records share their people, at a genome's
ratio of records to people, few enough for the exact posterior. The bound, the bound with its linear response over all
records at once, with the linear response summed over the blocks, and with that sum completed by the chance LD between the
blocks (``free_response``) each learn the prior; the posterior is on all records together each time. The genetic variance in the test people is exactly h2. The noise variance is known, or learned with
the prior on the same evidence; the learned h2 is the effects' share of the learned total variance.

    uv run --with msprime python -m benchmarks.shared_people --seeds 0 1 2 3
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.exact_blocks import ancestry_of, region, standardized
from benchmarks.exact_prior import Problem, learned_prior

PEOPLE, TEST_PEOPLE, RATIO = 3_000, 20_000, 0.6
# (regions, records of each, bases of each); without a length the records are independent.
DESIGNS = {"independent": (6, 300, None), "dense": (6, 300, 150_000), "thinned": (18, 100, 1_000_000)}
ARMS = ("bound", "corrected", "by_part", "free")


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


def one(job) -> dict:
    design, heritability, causal, seed, threads, sweeps, steps, learn_noise, arms = job
    started = time.time()
    with threadpool_limits(1), ThreadPoolExecutor(threads) as pool:
        most = PEOPLE if design != "thinned" else 2 * PEOPLE
        codes, ancestry, regions = cohort(design, seed, most)
        test, _spread = standardized(codes[:, most:], ancestry[most:])
        effective = effective_records(test @ test.T + 1e-9 * np.eye(regions.size), regions, TEST_PEOPLE)
        people = PEOPLE if design != "thinned" else int(np.clip(effective / RATIO, 500, most))
        train, spread = standardized(codes[:, :people], ancestry[:people])
        kept = (spread > 0) & (_spread > 0)
        train, test, regions = train[kept], test[kept], regions[kept]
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
        problem.rank = float(people - np.unique(ancestry[:people]).size)
        problem.parts = [np.flatnonzero(regions == value) for value in np.unique(regions)]
        if learn_noise:
            problem.square, problem.degrees = float(trait @ trait), problem.rank
        rows = learned_prior(problem, sweeps, steps, None, "two", arms, max(20, sweeps // 20), learn_noise)
    return {"setting": (design, heritability, causal, seed), "records": count, "people": people, "effective_over_people": effective / people, "seconds": time.time() - started, **rows}


def values_of(rows: dict, arm: str) -> list[float]:
    row = rows[arm]
    return [row["h2"] / (row["h2"] + row["noise"]), *row["exact_r2_slope"], *row.get("own_r2_slope", (np.nan, np.nan)),
            *(row[key][0] / row[key][1] if key in row else np.nan for key in ("error_real_and_claimed", "own_error_real_and_claimed"))]


def line(rows: dict) -> str:
    best = rows["exact"]
    text = [f"SHARED {rows['setting']} {rows['records']} records, {rows['people']} people, effective records over people {rows['effective_over_people']:.2f}, {rows['seconds']:.0f} s"
            + (f" EXACT OPTIMUM NOT REACHED by {best['NOT_THE_OPTIMUM']:.2f}" if "NOT_THE_OPTIMUM" in best else "")]
    for arm in ("exact", *(arm for arm in ARMS if arm in rows), "ridge"):
        row = rows[arm]
        lost = f", lost {-row['exact_evidence_less_best'][0]:.3f} ({row['exact_evidence_less_best'][1]:.3f})" if "exact_evidence_less_best" in row else ""
        own = f", one solution r2 {row['own_r2_slope'][0]:.4f} slope {row['own_r2_slope'][1]:.3f}" if "own_r2_slope" in row else ""
        text.append(f"  {arm}: h2 {values_of(rows, arm)[0]:.4f} noise {row['noise']:.4f}, r2 {row['exact_r2_slope'][0]:.4f} slope {row['exact_r2_slope'][1]:.3f}{own}, error over claimed {values_of(rows, arm)[5]:.2f} {values_of(rows, arm)[6]:.2f}{lost}{' NOT USABLE' if 'NOT_USABLE' in row else ''}")
    return "\n".join(text)


def table(found: list[dict]) -> str:
    """Per setting and arm the mean over traits and its standard error, and the same for the arm less the exact one on the same traits."""
    text = []
    for setting in dict.fromkeys(rows["setting"][:3] for rows in found):
        traits = [rows for rows in found if rows["setting"][:3] == setting]
        text.append(f"TABLE {setting} {len(traits)} traits: h2, r2, slope under the exact posterior; r2, slope of one solution; real over claimed squared error, exact posterior and one solution")
        exact = np.array([values_of(rows, "exact") for rows in traits])
        for arm in ("exact", *(arm for arm in ARMS if arm in traits[0])):
            values = np.array([values_of(rows, arm) for rows in traits])
            shown = [values] if arm == "exact" else [values, values[:, :3] - exact[:, :3]]
            if arm in ("by_part", "free"):  # against the correction over all records at once
                shown.append(values[:, :3] - np.array([values_of(rows, "corrected") for rows in traits])[:, :3])
            text.append(f"  {arm}: " + "".join(label + ", ".join(f"{mean:.4f} ({error:.4f})" for mean, error in zip(part.mean(axis=0), part.std(axis=0, ddof=1) / np.sqrt(len(traits)))) for label, part in zip(("", "; less exact ", "; less corrected "), shown)))
    return "\n".join(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--designs", nargs="+", default=list(DESIGNS), choices=list(DESIGNS))
    parser.add_argument("--heritability", type=float, nargs="+", default=[0.2, 0.5])
    parser.add_argument("--causal", type=float, nargs="+", default=[1.0, 0.1, 0.01])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--sweeps", type=int, default=1_000)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS, help="bound, corrected and by_part are always needed")
    parser.add_argument("--learn-noise", action="store_true")
    parser.add_argument("--threads", type=int, default=4, help="of each data set; the data sets run side by side")
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()
    # Seed by seed, so that a run that ends early holds whole seeds.
    jobs = [(design, heritability, causal, seed, arguments.threads, arguments.sweeps, arguments.steps, arguments.learn_noise, arguments.arms)
            for seed in arguments.seeds for design in arguments.designs for heritability in arguments.heritability for causal in arguments.causal]
    found = []
    with ProcessPoolExecutor(max(1, arguments.workers // arguments.threads)) as pool:
        for job in as_completed([pool.submit(one, job) for job in jobs]):
            rows = job.result()
            found.append(rows)
            print("PEOPLE", json.dumps(rows, default=float), flush=True)
            print(line(rows), flush=True)
            if len(found) % (len(jobs) // len(arguments.seeds)) == 0 and len(found) > len(jobs) // len(arguments.seeds):
                print(table([rows for rows in found]), flush=True)


if __name__ == "__main__":
    main()
