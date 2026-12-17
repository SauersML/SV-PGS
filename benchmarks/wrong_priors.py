"""Twenty data sets where the fit's criterion prefers a wrong prior: the standing test for whatever is meant to cure that.

    uv run python benchmarks/wrong_priors.py OUT --methods main=HEAD joint=COMMIT --at-once 4
    uv run python benchmarks/wrong_priors.py OUT --methods main=HEAD --arms true_prior near_start --at-once 4

The draws are those of ``correctness.py`` with strong LD, an effect in every record and heritability .2: in ``RUNAWAY`` the fit learned
1.5 to 117,000 times the true prior variance, ``ORDINARY`` are the first ten others. Each package is unpacked from its commit. Its arms:

``own``         the package as it is
``true_prior``  with the prior the effects were drawn from; it learns only the noise
``near_start``  begun at one narrow bell with the variance that an exact normal model learns from the same people

``evidence`` is what the package compares two ends of a search by: ``bound``, its bound on the log evidence, less the penalty on the prior's
shape. ``apart`` is how far the fit's score lies from the exact posterior's under the prior it learned (``--sampled``), over that score's standard deviation.
``python -m benchmarks.summarize wrong_priors`` makes ``cures.tsv``: the share of the lost r2 that each method wins back."""
from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import correctness  # noqa: E402
from benchmarks.summarize import FITS, read_table, table_text  # noqa: E402

SETTING = "strong_ld_1_causal_h0.2"
RUNAWAY = (1, 4, 15, 24, 32, 44, 49, 67, 75, 76)
ORDINARY = (0, 2, 3, 5, 6, 7, 8, 9, 10, 11)
ARMS = {"own": "full", "true_prior": "oracle", "near_start": "full_near_start"}
BASE, BEST = "main", "main, true_prior"
"""The methods between whose r2 a cure is placed."""
MEASURES = ("bound", "evidence", "exact", "sampled", "sampled_error", "apart", "apart_chains", "learned_variance", "people_genetic", "widest", "people_variance")
SECONDS = 900
RARE = 0.01


def widest(law: dict[str, np.ndarray]) -> float:
    """The share of the learned prior's total that its widest components carry, those that hold at most ``RARE`` of the records."""
    variance, weight, scale = np.exp(law["nodes"]), np.exp(law["log_density"]), np.exp(law["log_scale"])
    order = np.argsort(-variance)
    weight = weight[:, order] / weight.sum(axis=1, keepdims=True)
    worth = weight * variance[order]
    rare, whole = np.where(np.cumsum(weight, axis=1) <= RARE, worth, 0.0).sum(axis=1), worth.sum(axis=1)
    return float((scale * rare[law["class_index"]]).sum() / (scale * whole[law["class_index"]]).sum())


def exact_evidence(draw: correctness.Draw, noise: float) -> float:
    """The log evidence of the true prior, whose effects are normal, at this noise, with flat covariates; a constant of the data is left out."""
    genotypes, trait = (correctness.beyond_covariates(draw, values[..., : correctness.TRAINED]) for values in (draw.dosage, draw.trait))
    weighted = np.exp(0.5 * (draw.log_scale + draw.nodes[-1]))[:, None] * genotypes
    precision = np.eye(correctness.RECORDS) + weighted @ weighted.T / noise
    seen = weighted @ trait / noise
    freedom = correctness.TRAINED - draw.covariates.shape[1]
    return float(-0.5 * (freedom * np.log(2.0 * np.pi * noise) + np.linalg.slogdet(precision)[1] + trait @ trait / noise - seen @ np.linalg.solve(precision, seen)))


def sampled(draw: correctness.Draw, scoring, law: dict[str, np.ndarray], noise: float, sweeps: int) -> tuple[float, float, np.ndarray]:
    """Of the prior ``law`` that a fit ended with, at this noise, by chains and not by the fit: the log evidence (``gibbs.log_evidence``), with the same constant left
    out as in ``exact_evidence``, its Monte Carlo error, and each chain's posterior mean of the effects."""
    from benchmarks import gibbs
    from sv_pgs.dosage_store import CODES_PER_DOSAGE

    genotypes, trait = (correctness.beyond_covariates(draw, values[..., : correctness.TRAINED]) for values in (draw.dosage[np.asarray(scoring.store_rows)], draw.trait))
    length = np.linalg.norm(genotypes, axis=1)
    genotypes /= length[:, None]
    log_density, square = law["log_density"], np.square(length * CODES_PER_DOSAGE / np.asarray(scoring.signed_scales, dtype=np.float64))
    variance = np.exp(law["log_scale"][:, None] + law["nodes"]) * square[:, None]
    problem = (genotypes @ genotypes.T, genotypes @ trait, noise, log_density - np.logaddexp.reduce(log_density, axis=1, keepdims=True), law["class_index"], variance, sweeps, draw.seed)
    above, error = gibbs.log_evidence(*problem)
    freedom = correctness.TRAINED - draw.covariates.shape[1]
    return float(above - 0.5 * (freedom * np.log(2.0 * np.pi * noise) + trait @ trait / noise)), error, gibbs.sample(*problem).mean / np.sqrt(square)


def apart(draw: correctness.Draw, scoring, chains: np.ndarray) -> dict[str, float]:
    """How far the fit's scores of new people lie from the exact posterior's under its own prior (``chains`` [chains, effects]), over that score's standard deviation, and that
    score's own Monte Carlo error."""
    from sv_pgs.dosage_store import CODES_PER_DOSAGE

    dosage = draw.dosage - draw.dosage[:, : correctness.TRAINED].mean(axis=1)[:, None]
    people = dosage[np.asarray(scoring.store_rows), correctness.TRAINED :] * (CODES_PER_DOSAGE / np.asarray(scoring.signed_scales, dtype=np.float64))[:, None]
    exact = chains @ people
    size = exact.mean(axis=0).std()
    return {
        "apart": float(np.sqrt(np.square(np.asarray(scoring.coefficients) @ people - exact.mean(axis=0)).mean()) / size),
        "apart_chains": float(np.sqrt(exact.var(axis=0, ddof=1).mean() / len(exact)) / size),
    }


def one(out: Path, method: str, commit: str, arm: str, seed: int, sweeps: int) -> None:
    """One fit in this process, with the package of the working directory."""
    sys.path.insert(0, os.getcwd())
    from benchmarks.prior_study import arms
    from sv_pgs import stage2_wiring

    draw, fit_arm, judged, kept = correctness.drawn(correctness.SETTINGS[SETTING], seed), arms.fit_arm, correctness.judged, {}
    fit_models = stage2_wiring.fit_models

    def keeping_fit(*arguments, **options):
        kept["fitted"] = fit_models(*arguments, **options)
        return kept["fitted"]

    def keeping(*arguments, **options) -> list[dict]:
        found = fit_arm(*arguments, **options)
        kept["result"] = found[0]
        return found

    def with_people(draw, mean: np.ndarray, draws: np.ndarray) -> dict:
        scored = draw.dosage[:, correctness.TRAINED :]
        kept["people"] = float((draws.T @ scored).var(axis=1).mean() / (draw.effects @ scored).var())
        return judged(draw, mean, draws)

    def too_long(_signal, _frame) -> None:
        raise TimeoutError(f"no end after {SECONDS} s")

    signal.signal(signal.SIGALRM, too_long)
    signal.alarm(SECONDS)
    began = time.time()
    try:
        with patch.object(arms, "fit_arm", keeping), patch.object(correctness, "judged", with_people), patch.object(stage2_wiring, "fit_models", keeping_fit):
            found = correctness.by_the_package(draw, ARMS[arm])
        meta = kept["result"]["meta"]
        found |= {"bound": meta["bounds"][-1], "evidence": meta["evidence"][-1], "seconds": round(meta["fit_seconds"], 2), "people_genetic": kept.get("people"), "widest": widest(kept["result"]["prior"])}
        if arm == "true_prior":
            found["exact"] = exact_evidence(draw, float(kept["fitted"].noise_variance[0]))
    except Exception as error:  # noqa: BLE001 - whatever ends a fit is its row
        found = {"note": f"no score: {type(error).__name__}: {error}"[:200]}
    signal.alarm(0)
    if sweeps and "bound" in found:
        found["sampled"], found["sampled_error"], chains = sampled(draw, kept["fitted"].scoring[0], kept["result"]["prior"], float(kept["fitted"].noise_variance[0]), sweeps)
        found |= apart(draw, kept["fitted"].scoring[0], chains)
    row = {"seed": seed, "method": method if arm == "own" else f"{method}, {arm}", "commit": commit[:8], "seconds": round(time.time() - began, 2), **found}
    (out / "rows" / f"{method}.{arm}.{seed}.json").write_text(json.dumps(row))


def fits(out: Path, methods: dict[str, str], chosen: list[str], at_once: int, sweeps: int) -> None:
    """Every fit that has no row yet, and ``fits.tsv`` from all rows."""
    (out / "rows").mkdir(parents=True, exist_ok=True)
    repository = Path(__file__).resolve().parents[1]
    methods = {name: subprocess.run(["git", "-C", str(repository), "rev-parse", "--verify", f"{commit}^{{commit}}"], stdout=subprocess.PIPE, check=True, text=True).stdout.strip() for name, commit in methods.items()}
    share = max(1, len(os.sched_getaffinity(0)) // at_once)
    threads = {name: "1" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")} | {"NUMBA_NUM_THREADS": str(share)}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch, ThreadPoolExecutor(at_once) as pool:
        trees = {commit: correctness.unpacked(commit, Path(scratch) / commit[:8]) for commit in dict.fromkeys(methods.values())}

        def run(part: tuple[int, tuple[str, str], str]) -> None:
            seed, (method, commit), arm = part
            if (out / "rows" / f"{method}.{arm}.{seed}.json").exists():
                return
            command = [sys.executable, os.path.abspath(__file__), str(out), "--one", method, commit, arm, str(seed), str(sweeps)]
            with (out / "rows" / f"{method}.{arm}.{seed}.log").open("w") as log:
                # Kernels compiled once for each package, and not shared between two of them.
                ended = subprocess.run(command, cwd=trees[commit], env=os.environ | threads | {"NUMBA_CACHE_DIR": str(trees[commit] / "kernels")}, stderr=log).returncode
            print(f"{method} {arm} {seed}: {'done' if not ended else f'ended with {ended}'}", file=sys.stderr, flush=True)

        list(pool.map(run, itertools.product((*RUNAWAY, *ORDINARY), methods.items(), chosen)))
    setting = correctness.SETTINGS[SETTING]
    same = {"scenario": SETTING, "heritability": setting.heritability, "trained": "all", "people": correctness.TRAINED, "records": correctness.RECORDS, "variants": "all", "scored": "all", "cores": share,
            "tool": "SV-PGS", "python": platform.python_version()}
    rows = [same | json.loads(path.read_text()) for path in sorted((out / "rows").glob("*.json"))]
    for row in rows:
        row["converged"] = {True: "yes", False: "no"}.get(row.get("converged"), "")
    (out / "fits.tsv").write_text(table_text((*FITS, *MEASURES), sorted(rows, key=lambda row: (row["method"], row["seed"]))))
    print(tables(out)["cures.tsv"])


def tables(folder: Path) -> dict[str, str]:
    """``cures.tsv``: for each method and group of draws, the r2 that is missing to the true prior, the share of ``BASE``'s loss won back, and the
    learned variance. Only draws that the method, ``BASE`` and ``BEST`` all scored."""
    r2: dict[str, dict[int, float]] = {}
    learned: dict[str, dict[int, float]] = {}
    for row in read_table(folder / "fits.tsv", (*FITS, *MEASURES)):
        if row["r2"] and row["people_variance"]:
            r2.setdefault(row["method"], {})[int(row["seed"])] = float(row["r2"])
            learned.setdefault(row["method"], {})[int(row["seed"])] = float(row["learned_variance"])
    rows = []
    for (group, draws), method in itertools.product((("runaway", RUNAWAY), ("ordinary", ORDINARY)), r2):
        both = [seed for seed in draws if all(seed in r2.get(name, {}) for name in (method, BASE, BEST))]
        if not both:
            continue
        lost, base = (sum(r2[BEST][seed] - r2[name][seed] for seed in both) for name in (method, BASE))
        sizes = [learned[method][seed] for seed in both]
        rows.append({"group": group, "method": method, "draws": len(both), "r2_lost": lost / len(both), "won_back": 1.0 - lost / base, "learned_median": statistics.median(sizes),
                     "within_twofold": sum(0.5 <= size <= 2.0 for size in sizes)})
    return {"cures.tsv": table_text(("group", "method", "draws", "r2_lost", "won_back", "learned_median", "within_twofold"), rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--methods", nargs="+", default=[], metavar="METHOD=COMMIT")
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=["own"])
    parser.add_argument("--at-once", type=int, default=1, help="processes, each on its share of the cores")
    parser.add_argument("--sampled", type=int, default=0, metavar="SWEEPS", help="also sample the exact evidence and posterior of each fit's prior, with so many sweeps at each of 64 powers of the likelihood")
    parser.add_argument("--one", nargs=5, help=argparse.SUPPRESS)
    given = parser.parse_args()
    if given.one:
        method, commit, arm, seed, sweeps = given.one
        return one(given.out, method, commit, arm, int(seed), int(sweeps))
    fits(given.out.resolve(), dict(item.split("=") for item in given.methods), given.arms, given.at_once, given.sampled)


if __name__ == "__main__":
    main()
