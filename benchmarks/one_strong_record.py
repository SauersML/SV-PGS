"""One record acts on a trait measured in few people: does the fit find it, or does it stop where no record has an effect?

    python -m benchmarks.one_strong_record OUT --method NAME [--seeds 0 48] [--workers 4] [--commit SHA]

The search for the prior can start and end at "no effect". Then the whole signal is lost, r2 near 0 instead of near 1, which a mean over ordinary traits
hides. A data set is a function of its seed: 140 people in training and 500 to score, 2,877 records, from unlinked to closely linked, one of them causal with a
fifth of the trait's variance. It is made as in ``benchmarks.failures``. ``OUT`` gets one row per fit, in the columns of ``summarize.FITS`` and ``ridge_r2``.

``tables`` makes ``lost.tsv`` in the results' folder: how many signals each method loses. One is lost where the method's r2 is less than half of the best that
any method in the folder has for the same data set, and that best one is at least ``FOUND``.
"""
from __future__ import annotations

import argparse
import multiprocessing
import os
import platform
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean, median
from unittest import mock

import numpy as np

from benchmarks import failures, summarize

PEOPLE, RECORDS, HERITABILITY, CAUSAL = 140, 2_877, 0.2, 1
FOUND = 0.1
LOST = ("method", "data_sets", "found_by_any", "lost", "mean_r2", "median_seconds", "lost_seeds", "commit")


def data_set(seed: int) -> failures.Data:
    rng, rows = np.random.default_rng([20_261_217, seed]), PEOPLE + failures.SCORED
    data = failures.Data(
        rng=rng, people=PEOPLE, dosage=failures.linked_dosages(rng, rows, RECORDS), covariates=rng.normal(size=(rows, 1)), genetic=np.empty(0),
        targets=np.empty(0), kinds=["quantitative"], training=(np.arange(rows) < PEOPLE)[:, None], heritability=HERITABILITY, causal=CAUSAL,
    )
    genetic, value = failures.trait(data, "quantitative")
    data.genetic, data.targets = genetic[:, None], value[:, None]
    return data


def fit(seed: int) -> dict[str, object]:
    from sv_pgs.dosage_store import DosageStore
    from tests.budgets import cpu_budget
    from tests.stores import write_store

    data = data_set(seed)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        write_store(Path(folder) / "store", [{"chr22": data.dosage.T}])
        (row,) = failures.attempt(data, DosageStore.open(Path(folder) / "store"), cpu_budget(data.memory, 1), Path(folder) / "work")
    return {"seed": seed, **row, "note": "" if row["outcome"] == "score" else f"{row['outcome']}: {row['note']}"}


def tables(folder: Path) -> dict[str, str]:
    fits = [row for methods in summarize.read_fits(folder, ("ridge_r2",)).values() for seeds in methods.values() for row in seeds.values()]
    best: dict[str, float] = {}
    for row in fits:
        best[row["seed"]] = max(best.get(row["seed"], 0.0), float(row["r2"] or 0.0))
    lines = []
    for method in dict.fromkeys(row["method"] for row in fits):
        own = [row for row in fits if row["method"] == method]
        found = [row for row in own if best[row["seed"]] >= FOUND]
        lost = [row["seed"] for row in found if float(row["r2"] or 0.0) < 0.5 * best[row["seed"]]]
        lines.append({
            "method": method, "data_sets": len(own), "found_by_any": len(found), "lost": len(lost), "mean_r2": fmean(float(row["r2"] or 0.0) for row in own),
            "median_seconds": median(float(row["seconds"]) for row in own), "lost_seeds": " ".join(sorted(lost, key=int)),
            "commit": " ".join(dict.fromkeys(row["commit"][:8] for row in own)),
        })
    return {"lost.tsv": summarize.table_text(LOST, lines)}


def main() -> None:
    from benchmarks.compare_commits import git

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--method", required=True, help="the version's name in the tables")
    parser.add_argument("--seeds", type=int, nargs=2, default=(0, 48), metavar=("FIRST", "END"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--commit", help="the package's commit, where this isn't a checkout")
    arguments = parser.parse_args()
    same = {
        "scenario": "one strong record", "heritability": HERITABILITY, "trained": "all", "people": PEOPLE, "records": RECORDS, "variants": "all",
        "method": arguments.method, "scored": "all", "cores": 1, "commit": arguments.commit or git("rev-parse", "HEAD"), "python": platform.python_version(),
    }
    with mock.patch.dict(os.environ, failures.ONE_THREAD), ProcessPoolExecutor(arguments.workers, multiprocessing.get_context("spawn")) as pool:
        rows = [same | row for row in pool.map(fit, range(*arguments.seeds))]
    arguments.out.write_text(summarize.table_text((*summarize.FITS, "ridge_r2"), rows), encoding="utf-8")


if __name__ == "__main__":
    main()
