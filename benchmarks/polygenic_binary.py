"""A yes/no trait to which every variant adds a little: how much genetic variance a commit's fit learns, and how good its risks are.

    uv run python -m benchmarks.polygenic_binary --commit COMMIT --out fits.tsv

5,000 people in training and 10,000 in test have 3,000 variants without linkage disequilibrium. Each variant's effect comes from one
normal distribution, and the risk is logistic, with genetic variance 1 on its scale and one covariate. A trait is a function of its
seed; the share of cases moves only the intercept. Three methods: ``binary`` is the commit's fit; ``quantitative`` is its fit to the
zeros and ones as numbers, whose score 5,000 further people turn into a risk; ``ridge`` is logistic regression with one normal prior
that is told the true variance, which no fit here is.

One row per fit is added to ``--out``, in the columns of ``results/README.md`` and a few more; a fit's method has its commit in its name.
``r2`` is that of the true genetic value and ``slope`` the slope of the log odds on the genetic score with the covariate beside it, both in the test people. ``learned_variance`` is the posterior mean of the sum of squared
effects per standardized genotype: about 1 is right for ``binary``; ``quantitative`` has it in units of the zeros and ones. ``note`` is
what the package says about a fit that it could not confirm on a finer grid of variances. The commit's package and the test helpers
that write its store are unpacked into a temporary folder; the installed packages are this checkout's.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import platform
import re
import resource
import shutil
import signal
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from multiprocessing import get_context
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(name, "2")

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, log_expit, logit

TRAINING, CALIBRATION, TEST, VARIANTS = 5_000, 5_000, 10_000, 3_000
COVARIATE_EFFECT = 0.3
METHODS = ("binary", "quantitative", "ridge")
COLUMNS = ("scenario", "heritability", "seed", "trained", "people", "records", "variants", "method", "scored", "r2", "slope", "converged", "seconds", "peak_gb", "cores",
           "commit", "tool", "python", "processor", "note", "tested", "cases", "auc", "auc_of_true_risk", "excess_log_loss", "learned_variance", "blas")


class Stopped(BaseException):
    """A fit reached its limit. Not an ``Exception``, so nothing in the package takes it for a failed step."""


def simulate(seed: int, share: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(allele counts [people, variants], covariate, genetic value, log odds of the true risk, outcome)."""
    rng, people = np.random.default_rng(5_000 + seed), TRAINING + CALIBRATION + TEST
    frequency = rng.uniform(0.05, 0.5, VARIANTS)
    counts = (rng.random((people, VARIANTS)) < frequency).astype(np.int8) + (rng.random((people, VARIANTS)) < frequency).astype(np.int8)
    effects = rng.normal(size=VARIANTS) / np.sqrt(VARIANTS)
    genetic = ((counts - 2 * frequency) / np.sqrt(2 * frequency * (1 - frequency))) @ effects
    genetic = (genetic - genetic.mean()) / genetic.std()
    covariate = rng.normal(size=people)
    intercept = brentq(lambda level: expit(level + genetic + COVARIATE_EFFECT * covariate).mean() - share, -20, 20)
    odds = intercept + genetic + COVARIATE_EFFECT * covariate
    return counts, covariate, genetic, odds, (rng.random(people) < expit(odds)).astype(float)


def ridge(design: np.ndarray, outcome: np.ndarray, precision: np.ndarray) -> np.ndarray:
    """The coefficients that maximize the logistic log likelihood less half the squares weighted by ``precision``."""
    def loss(at: np.ndarray) -> tuple[float, np.ndarray]:
        linear = design @ at
        return -(outcome * linear + log_expit(-linear)).sum() + (precision * at * at).sum() / 2, design.T @ (expit(linear) - outcome) + precision * at

    def curvature(at: np.ndarray) -> np.ndarray:
        chance = expit(design @ at)
        return (design.T * (chance * (1 - chance))) @ design + np.diag(precision)

    return minimize(loss, np.zeros(design.shape[1]), jac=True, hess=curvature, method="trust-exact").x


def fit(task: tuple[str, float, int, int, Path | None]) -> dict[str, object]:
    """One fit's row, with the package that stands beside this file."""
    method, share, seed, limit, logs = task
    from all_of_us.held_out_comparison import auc_components, logistic_recalibration_coefficients
    from sv_pgs import fit_model
    from sv_pgs.artifact import predict
    from sv_pgs.compute_budget import ComputeBudget
    from sv_pgs.config import TraitType
    from sv_pgs.dosage_store import DosageStore
    try:
        from tests.stores import write_store
    except ImportError:  # commits before f0ed1fd7
        from tests.test_dosage_store import _write_store as write_store

    if Path(fit_model.__file__).resolve().parents[1] != Path(__file__).resolve().parents[1]:
        raise RuntimeError(f"would fit with the package at {fit_model.__file__}")
    counts, covariate, genetic, odds, outcome = simulate(seed, share)
    people = np.arange(outcome.size)
    training, test = people < TRAINING, people >= TRAINING + CALIBRATION
    calibration = ~training & ~test
    row: dict[str, object] = {"scenario": f"{share:.0%} cases", "seed": seed, "method": method, "cases": int(outcome[training].sum()),
                              "auc_of_true_risk": auc_components(outcome[test], expit(odds[test])).auc}
    log, start = io.StringIO(), time.perf_counter()

    def stop(*_: object) -> None:
        raise Stopped(f"at the limit of {limit} s")

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(limit)
    try:
        if method == "ridge":
            standardized = (counts - counts[training].mean(axis=0)) / counts[training].std(axis=0)
            design = np.column_stack([np.ones(people.size), covariate, standardized])
            effects = ridge(design[training], outcome[training], np.r_[0.0, 0.0, np.full(VARIANTS, float(VARIANTS))])
            score, chance = standardized @ effects[2:], expit(design @ effects)
        else:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch, contextlib.redirect_stderr(log):
                root = Path(scratch)
                write_store(root / "store", [{"chr22": 1000 * counts.T.astype(np.int64)}])
                store = DosageStore.open(root / "store")
                (root / "work").mkdir()
                budget = ComputeBudget("cpu", (), (), (), (), 1 << 31, 2)
                model = fit_model.fit(fit_model.FitRequest(
                    store=store, store_columns=people, covariates=covariate[:, None], covariate_names=("covariate",), covariate_columns=np.ones((1, 1), bool),
                    targets=np.where(training, outcome, np.nan)[:, None], training=training[:, None], model_names=("trait",),
                    trait_types=(TraitType.BINARY if method == "binary" else TraitType.QUANTITATIVE,), research_ids=tuple(f"p{person}" for person in people),
                    log_variance_offset=None, budget=budget, work_dir=root / "work", seed=3,
                ))
                predicted = predict(model, store, people, covariate[:, None], budget)
                draws = model.scoring[0].posterior_draws
                row["learned_variance"] = float(np.mean(np.sum(np.square(np.asarray(draws.tile(0, draws.shape[0]))), axis=0)))
            row["converged"] = "failed" if " FAILED: " in log.getvalue() else "no" if "DID NOT CONVERGE" in log.getvalue() else "yes"
            row["note"] = "; ".join(dict.fromkeys(re.findall(r"lattice check unresolved \(\{.*?\}\): ([^\n]*)", log.getvalue())))
            score, chance = predicted.genetic.means[:, 0], predicted.predictive_mean[:, 0]
            if method == "quantitative":
                linear = predicted.linear_predictor[:, 0]
                level, slope = logistic_recalibration_coefficients(linear[calibration], outcome[calibration]) if np.ptp(linear[calibration]) > 1e-12 else (logit(outcome[calibration].mean()), 0.0)
                chance = expit(level + slope * linear)
    except (Exception, Stopped) as error:  # a fit that fails is a result
        return row | {"converged": "no", "note": f"{type(error).__name__} {' '.join(str(error).split())[:200]}", "seconds": time.perf_counter() - start}
    finally:
        signal.alarm(0)
        if logs and method != "ridge":
            (logs / f"{method}_{share:.0%}_{seed}.log").write_text(log.getvalue())
    chance = np.clip(chance, 1e-12, 1 - 1e-12)
    beside = np.column_stack([np.ones(test.sum()), covariate[test], score[test]])
    size = np.linalg.lstsq(beside, logit(chance[test]))[0][2]  # of the score in the predicted log odds

    def log_loss(probability: np.ndarray) -> float:
        return float(-np.mean(np.where(outcome[test] > 0.5, np.log(probability[test]), np.log1p(-probability[test]))))

    return row | {
        "r2": np.corrcoef(score[test], genetic[test])[0, 1] ** 2 if np.ptp(score[test]) > 0 else 0.0, "auc": auc_components(outcome[test], chance[test]).auc,
        "slope": ridge(beside, outcome[test], np.zeros(3))[2] / size if np.ptp(score[test]) > 0 and size != 0 else "", "excess_log_loss": log_loss(chance) - log_loss(expit(odds)),
        "seconds": time.perf_counter() - start, "peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6),
    }


def main() -> None:
    from threadpoolctl import threadpool_info

    from benchmarks.compare_commits import git
    from benchmarks.contest import processor

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--commit", required=True, help="the commit of SV-PGS to fit with")
    parser.add_argument("--out", type=Path, required=True, help="the table of fits; rows are added to it")
    parser.add_argument("--cases", type=float, nargs="+", default=[0.5, 0.1], help="the shares of cases")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["binary"])
    parser.add_argument("--workers", type=int, default=1, help="fits at a time, each on two threads unless OPENBLAS_NUM_THREADS and its like say otherwise")
    parser.add_argument("--limit", type=int, default=7_200, help="seconds after which a fit is stopped")
    parser.add_argument("--logs", type=Path, help="a folder that gets each fit's log")
    arguments = parser.parse_args()
    sha = git("rev-parse", "--verify", f"{arguments.commit}^{{commit}}")
    kernels = sorted({str(library.get("architecture", library["internal_api"])) for library in threadpool_info() if library["user_api"] == "blas"})
    same = {"heritability": f"{1 / (1 + np.pi**2 / 3):.2f}", "trained": "all", "people": TRAINING, "records": VARIANTS, "variants": "all", "scored": "all", "tested": TEST,
            "cores": os.environ["OPENBLAS_NUM_THREADS"], "commit": sha[:8], "python": platform.python_version(), "processor": processor(), "blas": " ".join(kernels)}
    logs = arguments.logs and arguments.logs.resolve()
    if logs:
        logs.mkdir(parents=True, exist_ok=True)
    if not arguments.out.exists():
        arguments.out.write_text("\t".join(COLUMNS) + "\n")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        git("archive", "--output", f"{scratch}/tree.tar", sha, "sv_pgs", "tests", "benchmarks")
        with tarfile.open(f"{scratch}/tree.tar") as handle:
            handle.extractall(f"{scratch}/tree", filter="data")
        shutil.copy(__file__, f"{scratch}/tree/benchmarks/polygenic_binary.py")
        sys.path.insert(0, f"{scratch}/tree")  # the processes started below take this path, and with it the commit's package
        tasks = [(method, share, seed, arguments.limit, logs) for share, seed, method in product(arguments.cases, arguments.seeds, arguments.methods)]
        # A worker that dies ends the run with an error here; ``multiprocessing.Pool`` would wait for its row forever.
        with ProcessPoolExecutor(arguments.workers, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
            for fitting in as_completed([pool.submit(fit, task) for task in tasks]):
                row = fitting.result()
                fitted = row["method"] != "ridge"
                row |= same | {"tool": "SV-PGS" if fitted else "this repository"}
                if fitted:
                    row["method"] = " ".join(filter(None, (str(row["method"]), sha[:8], os.environ.get("OPENBLAS_CORETYPE"))))
                line = "\t".join(f"{value:.4g}" if isinstance(value := row.get(column, ""), float) else str(value) for column in COLUMNS)
                with arguments.out.open("a") as handle:
                    handle.write(line + "\n")
                print(line, flush=True)


if __name__ == "__main__":
    main()
