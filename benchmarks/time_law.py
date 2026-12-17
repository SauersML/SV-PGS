"""What drives the time and memory of a fit: small fits that differ in one knob, and what each part of them took.

    uv run --with msprime==1.4.5 python -m benchmarks.time_law cohort WORK
    uv run python -m benchmarks.time_law fits WORK people > rows.tsv
    uv run python -m benchmarks.time_law row LOG
    uv run python -m benchmarks.time_law tables benchmarks/results/time_law

``cohort`` simulates the people and draws the traits. ``fits`` fits every value of one knob, or the ``both`` sizes at once, for
each seed, one fit after the other: upwards for an even seed and downwards for an odd one, so that a machine that gets slower
doesn't look like a law. ``row`` reads the parts from the log of any fit. ``tables`` writes the laws, their check and the spread
of the repeated factors (``factor.tsv``) beside the rows they are made of.

A smaller size is the cohort's first people and first records, with a store of its own. A trait has the same causal records at
every number of people. Its heritability is ``HERITABILITY`` for each record, so one causal record explains as much at every size.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from statistics import median
from typing import NamedTuple

import numpy as np

from benchmarks import profile_log
from benchmarks.compare_commits import REPOSITORY, Unfinished, git, measured
from benchmarks.contest import processor
from benchmarks.simulate import CODES_PER_ALLELE, FREQUENCY_POWER, Size, simulate
from benchmarks.summarize import FITS, read_table, table_text

COHORT = Size(training=40_000, test=2_500, records=40_000, chromosomes=1, megabases=14.0, causal=400, heritability=0.05, early_migration=False)
HERITABILITY = 0.25 / 100_000
ORDERS = 4
"""The random orders in each fit's search for other solutions. The package's own number is 64; what one costs is the question here."""
SEEDS = 3


class Knobs(NamedTuple):
    people: int = 10_000
    records: int = 10_000
    width: int = 2_048
    """No LD block has more records."""
    share: float = 0.01
    """The share of records with an effect."""
    traits: int = 1
    cores: int = 2


VALUES = {
    "people": (2_500, 5_000, 10_000, 20_000, 40_000), "records": (2_500, 5_000, 10_000, 20_000, 40_000), "width": (512, 1_024, 2_048, 4_096, 8_192),
    "share": (0.001, 0.01, 0.1), "traits": (1, 2, 4, 8), "cores": (1, 2, 4, 8, 16),
}
BOTH = tuple(Knobs(people=size, records=size) for size in (2_500, 20_000, 40_000))
PARTS = (
    "seconds_reading", "seconds_factor", "seconds_band_solves", "seconds_products", "seconds_means", "seconds_around_means", "seconds_prior", "seconds_other_solutions",
    "seconds_rest",
)
COUNTS = ("rounds", "forms", "factor_least", "factor_most", "products", "product_columns", "solves", "sweeps", "other_solves", "other_sweeps", "ld_gb", "band_gb", "others_share")
OWN = ("knob", "width", "share", "traits", "route", *PARTS, *COUNTS, "remaining_gain", "issues")
"""The seconds of the parts add up to those of the fit. ``seconds_around_means`` is what the rounds' calls for the means took beside
the solves. ``products`` is how often the genotypes and the preparation were applied for the curvature, ``product_columns`` the same
times the columns; ``factor_least`` and ``factor_most`` are the quickest and the slowest preparation. ``others_share`` is the share of
the fit's processors that other programs took meanwhile: seconds with a large one say little. ``route`` is what the fit's sweeps went over:
the "band" of the LD or the "samples"."""


def covered(phases: list[profile_log.Phase]) -> float:
    """The seconds in which at least one of them ran: the solves of several traits run at the same time."""
    seconds, until = 0.0, -np.inf
    for phase in sorted(phases, key=lambda phase: phase.start):
        seconds += max(phase.end - max(phase.start, until), 0.0)
        until = max(until, phase.end)
    return seconds


def parts(text: str) -> dict[str, float]:
    """A fit's log as seconds and counts. A solve for the means is one of the search for other solutions if it ended after the last round."""
    phases = profile_log.parse(text.splitlines()).phases
    last = max((place for place, phase in enumerate(phases) if phase.name == "eb_iteration"), default=-1)

    def of(name: str, some: list[profile_log.Phase] = phases) -> list[profile_log.Phase]:
        return [phase for phase in some if phase.name == name]

    def total(some: list[profile_log.Phase], extra: str) -> float:
        return sum(float(phase.extra[extra]) for phase in some)

    forms, rounds = of("curvature_form"), of("eb_iteration")
    inside, others = (of("mean_field_solve", some) for some in (phases[: last + 1], phases[last + 1 :]))
    factors = [float(phase.extra["factor"]) for phase in forms]
    reading, asked, means, spent = sum(phase.seconds for phase in of("stage0")), total(rounds, "solve"), covered(inside), sum(phase.seconds for phase in rounds)
    return {
        "seconds_reading": reading, "seconds_factor": sum(factors), "seconds_band_solves": total(forms, "solves_s"), "seconds_products": total(forms, "products_s"),
        "seconds_means": means, "seconds_around_means": asked - means, "seconds_prior": spent - asked - sum(factors) - total(forms, "solves_s") - total(forms, "products_s"),
        "seconds_other_solutions": covered(others),
        "rounds": len(rounds), "forms": len(forms), "factor_least": min(factors, default=float("nan")), "factor_most": max(factors, default=float("nan")),
        "products": total(forms, "products"), "product_columns": sum(int(phase.extra["products"]) * int(phase.extra["rank"]) for phase in forms),
        "solves": len(inside), "sweeps": total(inside, "sweeps"), "other_solves": len(others), "other_sweeps": total(others, "sweeps"),
        "ld_gb": total(of("stage0"), "ld_gb"), "band_gb": max((float(phase.extra["gb"]) for phase in of("summary_band")), default=float("nan")),
    }


def cohort(work: Path) -> None:
    """The people, and every trait's genetic value at each number of records and each share: ``genetic.npy`` [records, share, trait, people]."""
    simulate(COHORT, 1, work / "whole")
    codes, frequency = np.load(work / "whole" / "codes.npy", mmap_mode="r"), np.load(work / "whole" / "records.npz")["frequency"]
    sizes, shares, traits = VALUES["records"], VALUES["share"], SEEDS * max(VALUES["traits"])
    rng = np.random.default_rng(20261216)
    chosen, effects = rng.random((COHORT.records, traits)), rng.standard_normal((COHORT.records, traits))
    effects *= (2.0 * frequency * (1.0 - frequency))[:, None] ** (FREQUENCY_POWER / 2)
    values = np.zeros((len(shares), traits, codes.shape[1]))
    genetic = np.empty((len(sizes), *values.shape), dtype=np.float32)
    for place, (first, end) in enumerate(zip((0, *sizes), sizes)):
        for start in range(first, end, 1_250):
            block = slice(start, start + 1_250)
            dosages = codes[block].astype(np.float32) / CODES_PER_ALLELE
            for number, share in enumerate(shares):
                values[number] += np.where(chosen[block] < share, effects[block], 0.0).T.astype(np.float32) @ dosages
        centred = values - values.mean(axis=-1, keepdims=True)
        genetic[place] = centred * np.sqrt(HERITABILITY * end / centred.var(axis=-1, keepdims=True))
    np.save(work / "genetic.npy", genetic)
    np.save(work / "noise.npy", rng.standard_normal((traits, codes.shape[1])))


def rows_of(people: int) -> np.ndarray:
    """The first ``people`` of the training people, then all who are scored."""
    return np.append(np.arange(people), np.arange(COHORT.training, COHORT.training + COHORT.test))


def cut(work: Path, people: int, records: int) -> None:
    """The store of one size, in a folder of its own."""
    from benchmarks.run_commit import store

    folder, rows = work / f"{people}x{records}", rows_of(people)
    folder.mkdir()
    np.save(folder / "codes.npy", np.load(work / "whole" / "codes.npy", mmap_mode="r")[:records][:, rows])
    table = np.load(work / "whole" / "records.npz")
    np.savez(folder / "records.npz", **{name: table[name] if name == "class_names" else table[name][:records] for name in table.files})
    store(folder, folder)
    (folder / "codes.npy").unlink()


def one(work: Path, folder: Path, seed: int, knobs: Knobs) -> None:
    """Fit and score; ``folder/found.json`` has the accuracy and the certificate, and the log the seconds."""
    from sv_pgs import stage2_wiring
    from sv_pgs.artifact import predict_models
    from sv_pgs.compute_budget import detect_compute_budget
    from sv_pgs.config import TraitType
    from sv_pgs.dosage_store import DosageStore
    from sv_pgs.fit_model import FitRequest, fit
    from sv_pgs.model_acceptance import acceptance

    widest = stage2_wiring._block_cap
    stage2_wiring._block_cap = lambda *given: min(knobs.width, widest(*given))
    whole, rows, chosen = np.load(work / "whole" / "people.npz"), rows_of(knobs.people), slice(seed * max(VALUES["traits"]), seed * max(VALUES["traits"]) + knobs.traits)
    genetic = np.load(work / "genetic.npy", mmap_mode="r")[VALUES["records"].index(knobs.records), VALUES["share"].index(knobs.share), chosen][:, rows].T.astype(np.float64)
    noise = np.load(work / "noise.npy", mmap_mode="r")[chosen][:, rows].T
    training, names = np.arange(rows.size) < knobs.people, tuple(f"trait{number}" for number in range(knobs.traits))
    covariates, store, budget = whole["covariates"][rows], DosageStore.open(work / f"{knobs.people}x{knobs.records}" / "store"), detect_compute_budget()
    model = fit(FitRequest(
        store=store, store_columns=np.arange(rows.size), covariates=covariates, covariate_names=tuple(map(str, whole["covariate_names"])),
        covariate_columns=np.ones((knobs.traits, covariates.shape[1]), dtype=bool), targets=genetic + noise * np.sqrt(1.0 - HERITABILITY * knobs.records),
        training=np.repeat(training[:, None], knobs.traits, axis=1), model_names=names, trait_types=(TraitType.QUANTITATIVE,) * knobs.traits,
        research_ids=tuple(f"person{row}" for row in rows), log_variance_offset=None, budget=budget, work_dir=folder / "work", seed=seed, mode_orders=ORDERS,
    ))
    score, truth = predict_models([model], store, np.flatnonzero(~training), covariates[~training], budget).genetic, genetic[~training]
    score, truth = score - score.mean(axis=0), truth - truth.mean(axis=0)
    along, square = np.sum(score * truth, axis=0), np.sum(score**2, axis=0)
    known = square > 0.0
    r2 = np.divide(along**2, square * np.sum(truth**2, axis=0), out=np.zeros(knobs.traits), where=known)
    verdict = acceptance(model.certificate, model.refusals)
    (folder / "found.json").write_text(json.dumps({
        "r2": float(r2.mean()), "slope": float(np.mean(along[known] / square[known])) if known.any() else None, "converged": "yes" if verdict["accepted"] else "no",
        "remaining_gain": float(np.max(model.certificate["remaining_gain"])), "issues": ",".join(sorted({issue["code"] for issue in verdict["issues"]})),
    }))


def busy_seconds(processors: Iterable[int]) -> float:
    """The time these processors have worked, for whatever program."""
    wanted = {f"cpu{number}" for number in processors}
    lines = (line.split() for line in Path("/proc/stat").read_text().splitlines())
    # user, nice, system, idle, waiting for a disk, interrupts, soft interrupts
    return sum(sum(map(int, (*fields[1:4], *fields[6:8]))) for fields in lines if fields[0] in wanted) / os.sysconf("SC_CLK_TCK")


def fitted(work: Path, knob: str, knobs: Knobs, seed: int, minutes: float) -> dict[str, object]:
    """One fit's row, also where it failed or its time was over."""
    size = work / f"{knobs.people}x{knobs.records}"
    itself = [sys.executable, "-m", "benchmarks.time_law"]
    if not size.exists():
        subprocess.run([*itself, "cut", str(work), str(knobs.people), str(knobs.records)], check=True, cwd=REPOSITORY)
    folder = work / "_".join(map(str, (knob, *knobs, seed)))
    folder.mkdir()
    processors = sorted(os.sched_getaffinity(0))[: knobs.cores]
    command = ["taskset", "-c", ",".join(map(str, processors)), *itself, "one", str(work), str(folder), str(seed), json.dumps(knobs)]
    environment = {**os.environ, "NUMBA_NUM_THREADS": str(knobs.cores), "OPENBLAS_NUM_THREADS": "1"}
    row: dict[str, object] = {
        "scenario": f"{knob} {getattr(knobs, knob)}" if knob in VALUES else knob, "heritability": HERITABILITY * knobs.records, "seed": seed, "trained": "all", "people": knobs.people, "records": knobs.records,
        "variants": "all", "method": "SV-PGS", "scored": "all", "cores": knobs.cores, "commit": git("rev-parse", "HEAD"), "python": platform.python_version(), "processor": processor(),
        "knob": knob, "width": knobs.width, "share": knobs.share, "traits": knobs.traits,
    }
    began, busy, own = time.perf_counter(), busy_seconds(processors), resource.getrusage(resource.RUSAGE_CHILDREN)
    try:
        spent, text = measured(command, folder / "fit.log", REPOSITORY, environment, 60.0 * minutes)
        row |= spent | json.loads((folder / "found.json").read_text())
    except Unfinished:
        text, row["note"] = (folder / "fit.log").read_text(), f"stopped after {minutes:.0f} minutes"
    except RuntimeError as error:
        text, row["note"] = (folder / "fit.log").read_text(), "failed: " + re.sub(r"\s+", " ", str(error).splitlines()[-1])[:120]
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    taken = busy_seconds(processors) - busy - (after.ru_utime - own.ru_utime + after.ru_stime - own.ru_stime)
    row["others_share"] = taken / (time.perf_counter() - began) / len(processors)
    shutil.rmtree(folder / "work", ignore_errors=True)
    row |= parts(text) | {"route": "band" if "band-accelerated full-data route" in text else "samples"}
    if "seconds" in row:
        row["seconds_rest"] = float(row["seconds"]) - sum(float(row[name]) for name in PARTS[:-1])
    return row


OPERATIONS = {
    "reading and LD, once": (("seconds_reading",), ()), "a factor": (("seconds_factor",), ("forms",)), "the quickest factor": (("factor_least",), ()),
    "a product with the genotypes": (("seconds_products",), ("products",)), "a step with the factor": (("seconds_band_solves",), ("products",)),
    "a sweep": (("seconds_means", "seconds_other_solutions"), ("sweeps", "other_sweeps")), "around the means, a round": (("seconds_around_means",), ("rounds",)),
    "the prior, a round": (("seconds_prior",), ("rounds",)), "one other solution": (("seconds_other_solutions",), ("other_solves",)), "the rest, once": (("seconds_rest",), ()),
    "GB of the LD band": (("band_gb",), ()), "GB at the peak": (("peak_gb",), ()),
    "rounds": (("rounds",), ()), "forms": (("forms",), ()), "products a form": (("products",), ("forms",)), "sweeps a solve": (("sweeps", "other_sweeps"), ("solves", "other_solves")),
}
"""What is fitted: the sum of the first columns over the sum of the second, or over 1."""
ARMS_OF = ("processor", "commit", "busy", "arm", "factors", "least", "median", "most", "over_twice_the_least", "seconds_spotrf_median", "queued_seconds_median", "others_seconds_median")
FITTED = 20_000
"""The laws are from fits with at most this many people and records and one knob moved."""


def cost(row: dict[str, str], operation: str) -> float:
    """What one time of ``operation`` took in a fit; not a number where the fit has none."""
    above, below = ([float(row[name] or "nan") for name in names] for names in OPERATIONS[operation])
    count = sum(below) if below else 1.0
    return sum(above) / count if count > 0.0 else float("nan")


def law(rows: list[dict[str, str]], operation: str) -> tuple[np.ndarray, np.ndarray, float]:
    """The logarithm at the middle size and the exponent of every knob, their standard errors, and the standard deviation of what is left."""
    middle, costs = Knobs(), np.array([cost(row, operation) for row in rows])
    design = np.array([[1.0, *(np.log(float(row[knob]) / getattr(middle, knob)) for knob in VALUES)] for row in rows])
    kept = np.isfinite(costs) & (costs > 0.0)
    design, logs = design[kept], np.log(costs[kept])
    moved = np.ptp(design, axis=0) > 0.0
    moved[0] = True
    free = len(logs) - int(moved.sum())
    found, errors = np.full(moved.size, np.nan), np.full(moved.size, np.nan)
    if free < 1:
        return found, errors, float("nan")
    found[moved], *_ = np.linalg.lstsq(design[:, moved], logs, rcond=None)
    left = logs - design[:, moved] @ found[moved]
    spread = np.sqrt(left @ left / free)
    errors[moved] = spread * np.sqrt(np.diag(np.linalg.pinv(design[:, moved].T @ design[:, moved])))
    return found, errors, float(spread)


def factor_arms(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Each setting of the repeated factor (``factor.tsv``) on each machine: the spread of one factor's seconds, and who had the processors."""
    groups: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(tuple(row[name] for name in ("processor", "commit", "busy", "arm")), []).append(row)
    made = []
    for (kind, commit, busy, arm), some in groups.items():
        seconds = [float(row["seconds"]) for row in some]
        made.append({"processor": kind, "commit": commit, "busy": busy, "arm": arm, "factors": len(some), "least": min(seconds), "median": median(seconds), "most": max(seconds),
                     "over_twice_the_least": sum(value > 2.0 * min(seconds) for value in seconds),
                     **{f"{name}_median": median(float(row[name] or "nan") for row in some) for name in ("seconds_spotrf", "queued_seconds", "others_seconds")}})
    return made


def tables(folder: Path) -> dict[str, str]:
    """``law.tsv``: each operation's cost at the middle size and its exponents. ``check.tsv``: the sizes the laws were not fitted to.
    ``factor_arms.tsv``: ``factor_arms``."""
    rows = [row for row in read_table(folder / "fits.tsv", (*FITS, *OWN)) if row["seconds"]]
    small = [row for row in rows if row["knob"] in VALUES and max(int(row["people"]), int(row["records"])) <= FITTED]
    laws, checks = [], []
    for operation in OPERATIONS:
        found, errors, spread = law(small, operation)
        laws.append({"operation": operation, "fits": len(small), "at_the_middle": float(np.exp(found[0])), "spread": spread,
                     **{knob: float(value) for knob, value in zip(VALUES, found[1:])}, **{f"{knob}_se": float(value) for knob, value in zip(VALUES, errors[1:])}})
        for people, records in ((40_000, 10_000), (10_000, 40_000), (20_000, 20_000), (40_000, 40_000)):
            seen = [cost(row, operation) for row in rows if (int(row["people"]), int(row["records"])) == (people, records) and row["knob"] in ("people", "records", "both")]
            if not (seen := [value for value in seen if np.isfinite(value)]):
                continue
            expected = float(np.exp(found[0] + np.nansum([found[1] * np.log(people / Knobs().people), found[2] * np.log(records / Knobs().records)])))
            ratio = float(np.mean(seen)) / expected
            checks.append({"operation": operation, "people": people, "records": records, "fits": len(seen), "predicted": expected, "observed": float(np.mean(seen)),
                           "ratio": ratio, "holds": "yes" if abs(ratio - 1.0) <= 0.25 else "no"})
    return {
        "law.tsv": table_text(("operation", "fits", "at_the_middle", *VALUES, "spread", *(f"{knob}_se" for knob in VALUES)), laws),
        "check.tsv": table_text(("operation", "people", "records", "fits", "predicted", "observed", "ratio", "holds"), checks),
        "factor_arms.tsv": table_text(ARMS_OF, factor_arms(read_table(folder / "factor.tsv", ("arm", "busy", "seconds", "seconds_spotrf", "queued_seconds", "others_seconds")))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("cohort").add_argument("work", type=Path)
    fits = commands.add_parser("fits")
    fits.add_argument("work", type=Path)
    fits.add_argument("knob", choices=(*VALUES, "both"))
    fits.add_argument("--seeds", type=int, nargs=2, metavar=("FIRST", "END"), default=(0, SEEDS))
    fits.add_argument("--most", type=float, help="leave out the values above this one")
    fits.add_argument("--minutes", type=float, default=40, help="one fit's time limit")
    commands.add_parser("row").add_argument("log", type=Path)
    commands.add_parser("tables").add_argument("folder", type=Path)
    cutting, single = commands.add_parser("cut"), commands.add_parser("one")
    for name, kind in (("work", Path), ("people", int), ("records", int)):
        cutting.add_argument(name, type=kind)
    for name, kind in (("work", Path), ("folder", Path), ("seed", int), ("knobs", json.loads)):
        single.add_argument(name, type=kind)
    given = parser.parse_args()
    if given.command == "cohort":
        cohort(given.work)
    elif given.command == "tables":
        for name, made in tables(given.folder).items():
            (given.folder / name).write_text(made, encoding="utf-8")
    elif given.command == "cut":
        cut(given.work, given.people, given.records)
    elif given.command == "one":
        one(given.work, given.folder, given.seed, Knobs(*given.knobs))
    elif given.command == "row":
        print(json.dumps(parts(given.log.read_text(errors="replace"))))
    else:
        settings = list(BOTH) if given.knob == "both" else [Knobs(**{given.knob: value}) for value in VALUES[given.knob] if given.most is None or value <= given.most]
        print(table_text((*FITS, *OWN), []), end="", flush=True)
        for seed in range(*given.seeds):
            for knobs in settings[:: -1 if seed % 2 else 1]:
                print(table_text((*FITS, *OWN), [fitted(given.work, given.knob, knobs, seed, given.minutes)]).splitlines()[1], flush=True)


if __name__ == "__main__":
    main()
