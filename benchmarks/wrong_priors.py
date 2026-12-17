"""Twenty data sets where the fit's criterion prefers a wrong prior: the standing test for whatever is meant to cure that.

    uv run python benchmarks/wrong_priors.py OUT --methods main=HEAD joint=COMMIT --at-once 4
    uv run python benchmarks/wrong_priors.py OUT --methods main=HEAD --arms true_prior near_start --at-once 4

The draws are those of ``correctness.py`` with strong LD, an effect in every record and heritability .2: in ``RUNAWAY`` the fit learned
1.5 to 117,000 times the true prior variance, ``ORDINARY`` are the first ten others. Each package is unpacked from its commit. Its arms:

``own``         the package as it is
``true_prior``  with the prior the effects were drawn from; it learns only the noise
``near_start``  begun at one narrow bell with the variance that an exact normal model learns from the same people

``evidence`` is what the package compares two ends of a search by: ``bound``, its bound on the log evidence, less the penalty on the prior's
shape. ``linked`` is what the bound leaves out because it treats linked records as independent (``linked_part``): for normal effects their sum is the
exact evidence. ``python -m benchmarks.summarize wrong_priors`` makes ``cures.tsv``: the share of the lost r2 that each method wins back."""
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
from dataclasses import replace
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
REACH = {"linked": None, "linked_128": 128, "linked_32": 32}
"""Which pairs of records count: all, or only those at most so many records apart."""
SOLUTIONS = ("linked_most", "nodewise", "nodewise_most", "nodewise_sd", "nodewise_move_sd", "capped", "capped_most", "solutions", "unfactored", "variance_most")
MEASURES = ("bound", "evidence", *REACH, *SOLUTIONS, "exact", "sampled", "sampled_error", "learned_variance", "people_genetic", "widest", "people_variance")
SECONDS = 900
NODE_DRAWS = 64
EACH = ("weight", "above_first", "variance_most", "least_eigenvalue", "linked", "nodewise", "capped")
"""``solutions.tsv``: a fit's solutions one by one; ``above_first`` is a solution's bound less the first one's."""
RARE = 0.01


def widest(law) -> float:
    """The share of the learned prior's total that its widest components carry, those that hold at most ``RARE`` of the records."""
    variance, kinds = np.exp(np.asarray(law.log_variance_grid, dtype=np.float64)), np.asarray(law.class_index)
    order, rare, whole = np.argsort(-variance), 0.0, 0.0
    for component, share in enumerate(law.weights):
        log_scale, log_density = law.prior_of(component) if getattr(law, "prior", None) is not None else (law.log_scale, law.log_density)
        weight = np.exp(np.atleast_2d(log_density))[:, order]
        weight /= weight.sum(axis=1, keepdims=True)
        worth, scale = weight * variance[order], share * np.exp(np.asarray(log_scale))
        rare += (scale * np.where(np.cumsum(weight, axis=1) <= RARE, worth, 0.0).sum(axis=1)[kinds]).sum()
        whole += (scale * worth.sum(axis=1)[kinds]).sum()
    return float(rare / whole)


def given_nodes(products: np.ndarray, ratio: np.ndarray, square: np.ndarray, log_density: np.ndarray, chances: np.ndarray) -> np.ndarray:
    """The part for each row of ``chances``, which draw every effect's component from its posterior: ``ratio`` is each component's variance over the
    noise by the genotype's square, ``square`` the effect's squared z score without its prior."""
    odds = log_density - 0.5 * np.log1p(ratio) + 0.5 * square[:, None] * ratio / (1.0 + ratio)
    odds = np.cumsum(np.exp(odds - odds.max(axis=1, keepdims=True)), axis=1)
    found = []
    for chance in chances:
        node = np.minimum((odds < chance[:, None] * odds[:, -1:]).sum(axis=1), odds.shape[1] - 1)
        chosen = ratio[np.arange(node.size), node]
        known = np.sqrt(chosen / (1.0 + chosen))
        whole = known[:, None] * products * known
        np.fill_diagonal(whole, 1.0)
        found.append(-float(np.log(np.diag(np.linalg.cholesky(whole))).sum()))
    return np.array(found)


def linked_part(draw: correctness.Draw, scoring) -> dict[str, float | None]:
    """-1/2 log|I + V^1/2 C V^1/2| in nats: V the effects' posterior variances, C the genotypes' products over the noise with 0 on the diagonal, the
    covariates taken out. A fit's solutions are weighed by their bounds and ``bound`` is the first one's, so the part is log sum (w / w_first) exp(part);
    ``linked_most`` is the largest summand's log. None where a matrix isn't positive definite, which can happen where an effect's posterior variance is
    above the noise over its genotype's square (``variance_most`` > 1; never for a normal prior), and for a law with several priors, which has no one
    bound. ``nodewise`` is the same with the mean part over ``NODE_DRAWS`` draws of every effect's component from its own posterior, V then being the
    variance given the components: always positive definite, and for each solution bound + part is at most the exact evidence. ``nodewise_most`` is the
    largest summand's log, ``nodewise_sd`` the part's standard deviation from one draw to the next and ``nodewise_move_sd`` that of its change when every
    variance of the prior grows by a tenth and the random numbers stay, both for the solution where they are largest. ``capped`` and ``capped_most`` take the least of V and the variance that the widest component of the effect's prior alone would
    leave, which is always positive definite too."""
    law, found = scoring.posterior_draws, dict.fromkeys((*REACH, *SOLUTIONS))
    if getattr(law, "prior", None) is not None:
        return found
    genotypes = correctness.beyond_covariates(draw, draw.dosage[np.asarray(scoring.store_rows), : correctness.TRAINED])
    genotypes /= np.linalg.norm(genotypes, axis=1, keepdims=True)
    products, count = genotypes @ genotypes.T, len(genotypes)
    apart = np.abs(np.subtract.outer(np.arange(count), np.arange(count)))
    parts: dict[str, list[float]] = {name: [] for name in REACH}
    largest, nodewise, capped, spread, least, rng = 0.0, [], [], [], [], np.random.default_rng(draw.seed)
    variance = np.exp(np.asarray(law.log_scale)[:, None] + np.asarray(law.log_variance_grid))
    log_density = np.atleast_2d(np.asarray(law.log_density))[np.asarray(law.class_index)]
    held = np.flatnonzero(law.weights)
    for component in held:
        alone = replace(law, shift=law.shift[[component]], omega=law.omega[[component]], weights=np.ones(1))
        square = alone.marginal_summary(0, count, np.zeros(count))[0]
        mean = (2.0 * square - alone.marginal_summary(0, count, np.sqrt(square))[0]) / (2.0 * np.sqrt(square))
        known = np.sqrt(np.maximum(square - mean**2, 0.0) * law.omega[component])
        largest = max(largest, float(np.square(known).max()))
        whole = known[:, None] * products * known
        np.fill_diagonal(whole, 1.0)
        least.append((float(np.square(known).max()), float(np.linalg.eigvalsh(whole)[0])))
        for name, reach in REACH.items():
            try:
                parts[name].append(-float(np.log(np.diag(np.linalg.cholesky(whole if reach is None else np.where(apart <= reach, whole, 0.0)))).sum()))
            except np.linalg.LinAlgError:
                parts[name].append(np.nan)
        ratio = variance * np.asarray(law.omega)[component][:, None]
        known = np.minimum(known, np.sqrt(ratio.max(axis=1) / (1.0 + ratio.max(axis=1))))
        whole = known[:, None] * products * known
        np.fill_diagonal(whole, 1.0)
        capped.append(-float(np.log(np.diag(np.linalg.cholesky(whole))).sum()))
        chances, square = rng.random((NODE_DRAWS, count)), np.square(np.asarray(law.shift)[component]) / np.asarray(law.omega)[component]
        given = given_nodes(products, ratio, square, log_density, chances)
        nodewise.append(float(given.mean()))
        spread.append((float(given.std(ddof=1)), float((given_nodes(products, 1.1 * ratio, square, log_density, chances) - given).std(ddof=1))))
    weights = np.asarray(law.weights, dtype=np.float64)[held]
    above = np.log(weights / law.weights[0])
    for name, values in parts.items():
        found[name] = float(np.logaddexp.reduce(above + values)) if np.all(np.isfinite(values)) else None
    factored = np.isfinite(parts["linked"])
    return found | {
        "linked_most": max((above + parts["linked"])[factored], default=None), "nodewise": float(np.logaddexp.reduce(above + nodewise)), "nodewise_most": float((above + nodewise).max()),
        "nodewise_sd": max(own for own, _move in spread), "nodewise_move_sd": max(move for _own, move in spread),
        "capped": float(np.logaddexp.reduce(above + capped)), "capped_most": float((above + capped).max()),
        "solutions": int(held.size), "unfactored": float(weights[~factored].sum()), "variance_most": largest,
        "each": [dict(zip(EACH, values)) for values in zip(weights.tolist(), above.tolist(), *zip(*least), [part if np.isfinite(part) else None for part in parts["linked"]], nodewise, capped)],
    }


def exact_evidence(draw: correctness.Draw, noise: float) -> float:
    """The log evidence of the true prior, whose effects are normal, at this noise, with flat covariates; a constant of the data is left out."""
    genotypes, trait = (correctness.beyond_covariates(draw, values[..., : correctness.TRAINED]) for values in (draw.dosage, draw.trait))
    weighted = np.exp(0.5 * (draw.log_scale + draw.nodes[-1]))[:, None] * genotypes
    precision = np.eye(correctness.RECORDS) + weighted @ weighted.T / noise
    seen = weighted @ trait / noise
    freedom = correctness.TRAINED - draw.covariates.shape[1]
    return float(-0.5 * (freedom * np.log(2.0 * np.pi * noise) + np.linalg.slogdet(precision)[1] + trait @ trait / noise - seen @ np.linalg.solve(precision, seen)))


def sampled_evidence(draw: correctness.Draw, scoring, noise: float, sweeps: int) -> tuple[float, float]:
    """The log evidence of the prior a fit ended with, at this noise, by chains and not by the fit (``gibbs.log_evidence``), with the same constant left
    out as in ``exact_evidence``, and its Monte Carlo error."""
    from benchmarks import gibbs

    law = scoring.posterior_draws
    genotypes, trait = (correctness.beyond_covariates(draw, values[..., : correctness.TRAINED]) for values in (draw.dosage[np.asarray(scoring.store_rows)], draw.trait))
    genotypes /= np.linalg.norm(genotypes, axis=1, keepdims=True)
    log_density = np.atleast_2d(np.asarray(law.log_density, dtype=np.float64))
    variance = np.exp(np.asarray(law.log_scale)[:, None] + np.asarray(law.log_variance_grid)) * (np.asarray(law.omega)[0] * noise)[:, None]
    above, error = gibbs.log_evidence(genotypes @ genotypes.T, genotypes @ trait, noise, log_density - np.logaddexp.reduce(log_density, axis=1, keepdims=True),
                                      np.asarray(law.class_index), variance, sweeps, draw.seed)
    freedom = correctness.TRAINED - draw.covariates.shape[1]
    return float(above - 0.5 * (freedom * np.log(2.0 * np.pi * noise) + trait @ trait / noise)), error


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
        found |= {"bound": meta["bounds"][-1], "evidence": meta["evidence"][-1], "people_genetic": kept.get("people"), "widest": widest(kept["fitted"].scoring[0].posterior_draws)}
        found |= linked_part(draw, kept["fitted"].scoring[0])
        if arm == "true_prior":
            found["exact"] = exact_evidence(draw, float(kept["fitted"].noise_variance[0]))
    except Exception as error:  # noqa: BLE001 - whatever ends a fit is its row
        found = {"note": f"no score: {type(error).__name__}: {error}"[:200]}
    signal.alarm(0)
    if sweeps and "bound" in found and getattr(kept["fitted"].scoring[0].posterior_draws, "prior", None) is None:
        found["sampled"], found["sampled_error"] = sampled_evidence(draw, kept["fitted"].scoring[0], float(kept["fitted"].noise_variance[0]), sweeps)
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
    each = [{"seed": row["seed"], "method": row["method"], "solution": place, **solution} for row in rows for place, solution in enumerate(row.get("each") or ())]
    (out / "solutions.tsv").write_text(table_text(("seed", "method", "solution", *EACH), each))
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
    parser.add_argument("--sampled", type=int, default=0, metavar="SWEEPS", help="also sample the exact evidence of each fit's prior, with so many sweeps at each of 64 powers of the likelihood")
    parser.add_argument("--one", nargs=5, help=argparse.SUPPRESS)
    given = parser.parse_args()
    if given.one:
        method, commit, arm, seed, sweeps = given.one
        return one(given.out, method, commit, arm, int(seed), int(sweeps))
    fits(given.out.resolve(), dict(item.split("=") for item in given.methods), given.arms, given.at_once, given.sampled)


if __name__ == "__main__":
    main()
