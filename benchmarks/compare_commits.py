"""Speed, memory, accuracy and calibration of two commits on one simulated cohort, on one machine.

    uv run --with msprime python -m benchmarks.compare_commits --size small
    uv run --with msprime python -m benchmarks.compare_commits --size medium --trait binary --repeats 1 COMMIT BASELINE

The commits default to HEAD and 58517c3. A commit that is not in the clone is fetched; give its full name.
``benchmarks/simulate.py`` makes the cohort: ``tiny``, ``cis``, ``small``, ``medium`` or ``large``. Each commit's
package fits it through ``sv-pgs fit`` and scores held-out people through ``sv-pgs score``, each in a process of its
own. The commits take turns in the order A B B A, so a machine that slows down does not favour either. A first run on
the tiny cohort compiles the kernels and is not counted.

The table gives, for each commit and their difference:

- seconds of the fit (the fastest repeat), of each phase the fit logs (``timing:`` lines; phases nest, so they do not add
  up), and of scoring; the peak resident memory of each step;
- accuracy on the test people: the R2 beyond the covariates (quantitative) or the AUC (binary), and the squared
  correlation with the simulated genetic value;
- calibration: the slope of the outcome on the score (1 is right), the share of outcomes inside the 90% predictive
  interval, and for a binary trait the logistic slope and intercept (1 and 0 are right); the mean log predictive density;
- the difference of the two commits' scores, and of one commit's repeats, in standard deviations of the score. Accuracy
  is the first repeat's.

A fit times one pass over the samples and one over the summary band and takes the cheaper route, so repeats can take
different ones: each repeat's line names its route. The caller's thread settings (OPENBLAS_NUM_THREADS and others) hold
for every fit.

An accuracy difference comes with its standard error from a paired bootstrap over the test people.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import tarfile
import tempfile
import threading
import time
import tomllib
from pathlib import Path

import numpy as np
from scipy.stats import norm, rankdata

from benchmarks.simulate import SIZES, simulate

BASELINE = "58517c3"
RUNNER = "benchmarks/run_commit.py"
TIMING = re.compile(r"timing: (\S+) ([0-9.]+) s")
ROUTE = re.compile(r"a pass costs .*: (.*) route")
REPOSITORY = Path(__file__).resolve().parents[1]
BOOTSTRAPS = 200
INTERVAL = 0.90


def git(*arguments: str) -> str:
    return subprocess.run(["git", "-C", str(REPOSITORY), *arguments], check=True, capture_output=True, text=True).stdout.strip()


class Unfinished(RuntimeError):
    """A step ran into the time limit."""


def resident_gb(process: int) -> float:
    """The memory of a process and its descendants now, shared pages counted once."""
    total, pending = 0, [process]
    while pending:
        folder = Path(f"/proc/{pending.pop()}")
        try:
            total += int(re.search(r"^Pss:\s+(\d+)", (folder / "smaps_rollup").read_text(), re.MULTILINE)[1])
            for thread in (folder / "task").iterdir():
                pending += map(int, (thread / "children").read_text().split())
        except (FileNotFoundError, ProcessLookupError):  # it ended meanwhile
            continue
    return total / 1e6


def measured(command: list[str], log: Path, folder: Path, environment: dict[str, str], limit: float | None = None) -> tuple[dict[str, float], str]:
    """Run ``command`` in ``folder``, for at most ``limit`` seconds: its seconds, its peak GB and what it printed. The
    peak is that of all its processes together, read every half second, or that of its largest one where that is higher."""
    peaks, ended = [0.0], threading.Event()

    def watch(process: int) -> None:
        while not ended.wait(0.5):
            peaks.append(resident_gb(process))

    started = time.perf_counter()
    with open(log, "w") as handle:
        process = subprocess.Popen(command, stdout=handle, stderr=handle, cwd=folder, env=environment, start_new_session=True)
        watcher = threading.Thread(target=watch, args=(process.pid,))
        watcher.start()
        stop = threading.Timer(limit or threading.TIMEOUT_MAX, os.killpg, (process.pid, signal.SIGKILL))
        stop.start()
        _, status, usage = os.wait4(process.pid, 0)
        stop.cancel()
    seconds, text = time.perf_counter() - started, log.read_text()
    ended.set()
    watcher.join()
    if status:
        late = limit is not None and seconds >= limit
        reason = f"did not finish in {limit:.0f} s" if late else f"ended with status {os.waitstatus_to_exitcode(status)}"
        raise (Unfinished if late else RuntimeError)(f"{' '.join(command)} {reason}. Its last lines:\n" + "\n".join(text.splitlines()[-40:]))
    return {"seconds": seconds, "peak_gb": max(*peaks, usage.ru_maxrss / 1e6)}, text


class Commit:
    """One commit's package, runner and Python environment, unpacked under ``root``."""

    def __init__(self, name: str, root: Path) -> None:
        try:
            self.sha = git("rev-parse", "--verify", f"{name}^{{commit}}")
        except subprocess.CalledProcessError:
            git("fetch", "-q", "origin", name)
            self.sha = git("rev-parse", "FETCH_HEAD")
        self.name = self.sha[:8]
        self.tree = root / self.name
        self.tree.mkdir(parents=True)
        archive = root / f"{self.name}.tar"
        git("archive", "--output", str(archive), self.sha, "sv_pgs", "pyproject.toml", "uv.lock")
        with tarfile.open(archive) as handle:
            handle.extractall(self.tree, filter="data")
        archive.unlink()
        own = git("ls-tree", "--name-only", self.sha, RUNNER)
        self.runner = self.tree / "runner" / "run_commit.py"
        self.runner.parent.mkdir()
        self.runner.write_text(git("show", f"{self.sha}:{RUNNER}") if own else (REPOSITORY / RUNNER).read_text())
        # Not this process's own Python: ``uv run --with`` gives it a newer NumPy than the lock file names.
        self.python = subprocess.run(["uv", "run", "-q", "--no-sync", "--project", str(REPOSITORY), "python", "-c", "import sys; print(sys.executable)"],
                                     check=True, capture_output=True, text=True).stdout.strip()
        if (self.tree / "uv.lock").read_bytes() != (REPOSITORY / "uv.lock").read_bytes():
            environment = self.tree / "environment"
            subprocess.run(["uv", "sync", "-q", "--frozen", "--no-install-project", "--project", str(self.tree)], check=True,
                           env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(environment)})
            self.python = str(environment / "bin" / "python")
        self.environment = {**os.environ, "PYTHONPATH": str(self.tree), "NUMBA_CACHE_DIR": str(self.tree / "numba")}
        found, numpy = subprocess.run([self.python, "-c", "import numpy, sv_pgs; print(sv_pgs.__file__); print(numpy.__version__)"],
                                      check=True, capture_output=True, text=True, cwd=root, env=self.environment).stdout.splitlines()
        if Path(found).resolve().parent != (self.tree / "sv_pgs").resolve():
            raise RuntimeError(f"{self.name} would run the package at {found}")
        locked = {package["name"]: package.get("version") for package in tomllib.loads((self.tree / "uv.lock").read_text())["package"]}
        if numpy != locked["numpy"]:
            raise RuntimeError(f"{self.name} would run with NumPy {numpy}; its lock file names {locked['numpy']}")

    def run(self, step: str, cohort: Path, work: Path, *trait: str, limit: float | None = None) -> dict:
        """Run one step in a process of its own: its seconds, its peak resident GB, its logged phases' seconds and the
        routes a fit took."""
        result, text = measured([self.python, str(self.runner), step, str(cohort), str(work), *trait], work / f"{step}.log", self.tree, self.environment, limit)
        phases: dict[str, float] = {}
        for phase, value in TIMING.findall(text):
            phases[phase] = phases.get(phase, 0.0) + float(value)
        return {**result, "phases": phases, "routes": ROUTE.findall(text)}


def beyond(covariates: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``values`` less their least-squares fit on the intercept and the covariates."""
    design = np.column_stack([np.ones(values.size), covariates])
    return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]


def score_beyond(covariates: np.ndarray, score: np.ndarray) -> np.ndarray:
    """``score`` beyond the covariates; zero where what is left is only rounding, as for a constant score."""
    left = beyond(covariates, score)
    return left if np.linalg.norm(left) > np.sqrt(np.finfo(np.float64).eps) * np.linalg.norm(score) else np.zeros(score.size)


def logistic(outcome: np.ndarray, predictor: np.ndarray) -> tuple[float, float]:
    """The maximum likelihood intercept and slope of a binary outcome on ``predictor``."""
    design, coefficients = np.column_stack([np.ones(outcome.size), predictor]), np.zeros(2)
    for _ in range(50):
        mean = 1 / (1 + np.exp(-design @ coefficients))
        step = np.linalg.solve((design * (mean * (1 - mean))[:, None]).T @ design, design.T @ (outcome - mean))
        coefficients += step
        if np.abs(step).max() < 1e-10:
            return float(coefficients[0]), float(coefficients[1])
    raise ValueError("the calibration regression did not converge")


def trait_of(cohort: Path, trait: str) -> tuple[str, np.ndarray, np.ndarray]:
    """Whether a trait is quantitative or binary (0 and 1), and everyone's outcome and genetic value. A cohort of many
    traits has a genetic value ``genetic_<trait>`` for each. A measured trait has none known: it is nan for everyone."""
    traits = np.load(cohort / "traits.npz")
    outcome, own = traits[trait], f"genetic_{trait}"
    return "binary" if np.isin(outcome, (0, 1)).all() else "quantitative", outcome, traits[own] if own in traits else traits["genetic"] if "genetic" in traits else np.full(outcome.shape, np.nan)


def per_person(trait: str, outcome: np.ndarray, scores: dict) -> np.ndarray | None:
    """The log predictive density of each test person's outcome; None where the method makes no such prediction."""
    if trait == "binary" and "predictive_mean" in scores:
        mean = scores["predictive_mean"]
        return np.where(outcome == 1, np.log(mean), np.log1p(-mean))
    if trait == "quantitative" and "predictive_variance" in scores:
        return norm.logpdf(outcome, scores["predictive_mean"], np.sqrt(scores["predictive_variance"]))
    return None


def accuracy(trait: str, outcome: np.ndarray, genetic: np.ndarray, covariates: np.ndarray, score: np.ndarray, log_density: np.ndarray | None) -> dict[str, float]:
    """An r2 is negative for a score that points the wrong way, so that chance alone gives 0 on average and not more."""
    result = {}
    residual, predicted = beyond(covariates, outcome), score_beyond(covariates, score)
    constant = not predicted.any()
    if trait == "binary":
        cases = outcome == 1
        ranks = rankdata(score)
        result["auc"] = float((ranks[cases].mean() - (cases.sum() + 1) / 2) / (~cases).sum())
    else:
        along = residual @ predicted
        result["r2"] = 0.0 if constant else float(along * abs(along) / (predicted @ predicted) / ((outcome - outcome.mean()) ** 2).sum())
    if not np.isnan(genetic).any():
        correlation = 0.0 if constant else np.corrcoef(beyond(covariates, genetic), predicted)[0, 1]
        result["genetic_r2"] = float(correlation * abs(correlation))
    if log_density is not None:
        result["log_density"] = float(log_density.mean())
    return result


def evaluate(cohort: Path, trait: str, scores: dict) -> dict[str, float]:
    people, (kind, outcome, genetic) = np.load(cohort / "people.npz"), trait_of(cohort, trait)
    test = ~people["training"]
    outcome, covariates, score = outcome[test], people["covariates"][test], scores["genetic_mean"]
    result = accuracy(kind, outcome, genetic[test], covariates, score, per_person(kind, outcome, scores))
    if kind == "binary" and "predictive_mean" in scores:
        mean = scores["predictive_mean"]
        result["calibration_intercept"], result["calibration_slope"] = logistic(outcome, np.log(mean) - np.log1p(-mean))
        result["predicted_less_observed_rate"] = float(mean.mean() - outcome.mean())
    elif kind == "quantitative":
        predicted = score_beyond(covariates, score)
        if predicted.any():
            result["calibration_slope"] = float(beyond(covariates, outcome) @ predicted / (predicted @ predicted))
        if "predictive_variance" in scores:
            half = norm.ppf(0.5 + INTERVAL / 2) * np.sqrt(scores["predictive_variance"])
            result[f"coverage_of_{INTERVAL:.0%}_interval"] = float((np.abs(outcome - scores["predictive_mean"]) <= half).mean())
    return result


def difference(cohort: Path, trait: str, new: dict, old: dict) -> dict:
    """How far apart the two commits' scores are, and the accuracy differences' bootstrap standard errors."""
    people, (kind, outcome, genetic) = np.load(cohort / "people.npz"), trait_of(cohort, trait)
    test = np.flatnonzero(~people["training"])
    outcome, genetic, covariates = outcome[test], genetic[test], people["covariates"][test]
    change, scale = new["genetic_mean"] - old["genetic_mean"], old["genetic_mean"].std()
    densities = [per_person(kind, outcome, scores) for scores in (new, old)]
    rng, draws = np.random.default_rng(0), []
    for _ in range(BOOTSTRAPS):
        rows = rng.integers(test.size, size=test.size)
        first, second = (accuracy(kind, outcome[rows], genetic[rows], covariates[rows], scores["genetic_mean"][rows], None if density is None else density[rows])
                         for scores, density in zip((new, old), densities))
        shared = [name for name in first if name in second]
        draws.append([first[name] - second[name] for name in shared])
    return {
        "score_correlation": float(np.corrcoef(new["genetic_mean"], old["genetic_mean"])[0, 1]),
        "score_rms_change_sd": float(np.sqrt((change**2).mean()) / scale), "score_largest_change_sd": float(np.abs(change).max() / scale),
        **({"variance_largest_relative_change": float(np.abs(new["genetic_variance"] / old["genetic_variance"] - 1).max())} if "genetic_variance" in new and "genetic_variance" in old else {}),
        "standard_errors": dict(zip(shared, np.std(draws, axis=0, ddof=1).tolist())),
    }


def compare(commits: list[Commit], cohort: Path, trait: str, repeats: int, root: Path, limit: float) -> dict:
    """Fit and score ``trait`` with every commit ``repeats`` times, in turns, and collect what the table shows. A fit that
    reaches ``limit`` seconds is reported and left out."""
    runs: dict[str, list[dict]] = {commit.name: [] for commit in commits}
    scores: dict[str, list[dict]] = {commit.name: [] for commit in commits}
    for repeat in range(repeats):
        for commit in commits if repeat % 2 == 0 else commits[::-1]:
            work = Path(tempfile.mkdtemp(prefix=f"{commit.name}.{trait}.", dir=root))
            (work / "store").symlink_to(root / commit.name / f"{cohort.name}.store" / "store")
            try:
                steps = {step: commit.run(step, cohort, work, trait, limit=limit) for step in ("fit", "score")}
            except Unfinished as error:
                print(f"{commit.name} {trait} repeat {repeat + 1}: {error}", flush=True)
                continue
            runs[commit.name].append(steps)
            scores[commit.name].append({name: values[:, 0] for name, values in np.load(work / "scores.npz").items() if values.ndim == 2})
            print(f"{commit.name} {trait} repeat {repeat + 1}: fit {steps['fit']['seconds']:.1f} s, {steps['fit']['peak_gb']:.2f} GB, route {steps['fit']['routes']}", flush=True)
    names = [name for name, finished in runs.items() if finished]
    result = {"trait": trait, "runs": runs, "accuracy": {name: evaluate(cohort, trait, scores[name][0]) for name in names}}
    for name in names:
        means = [score["genetic_mean"] for score in scores[name]]
        result["accuracy"][name]["repeats_differ_by_sd"] = float(max(np.sqrt(((mean - means[0]) ** 2).mean()) for mean in means) / means[0].std())
    if len(names) == 2:
        result["difference"] = difference(cohort, trait, scores[names[0]][0], scores[names[1]][0])
    return result


def table(result: dict) -> str:
    """The comparison as text: one row a measure, one column a commit."""
    names = list(result["accuracy"])
    best = {name: min(result["runs"][name], key=lambda steps: steps["fit"]["seconds"]) for name in names}
    rows: list[tuple[str, list[float], str]] = [("fit seconds", [best[name]["fit"]["seconds"] for name in names], "")]
    phases = {phase: None for name in names for phase in best[name]["fit"]["phases"]}
    rows += [(f"  {phase}", [best[name]["fit"]["phases"].get(phase, float("nan")) for name in names], "") for phase in phases]
    rows += [("fit peak GB", [max(steps["fit"]["peak_gb"] for steps in result["runs"][name]) for name in names], ""),
             ("score seconds", [min(steps["score"]["seconds"] for steps in result["runs"][name]) for name in names], ""),
             ("score peak GB", [max(steps["score"]["peak_gb"] for steps in result["runs"][name]) for name in names], "")]
    errors = result.get("difference", {}).get("standard_errors", {})
    for measure in result["accuracy"][names[0]] if names else ():
        rows.append((measure, [result["accuracy"][name].get(measure, float("nan")) for name in names], f"(se {errors[measure]:.5f})" if measure in errors else ""))
    lines = [f"{result['trait']:36s}" + "".join(f"{name:>14s}" for name in names) + ("       change" if len(names) == 2 else "")]
    for label, values, note in rows:
        change = ""
        if len(values) == 2:
            change = f"{values[0] / values[1]:12.3f}x" if "GB" in label or "seconds" in label or label.startswith("  ") else f"{values[0] - values[1]:+13.5f}"
        lines.append(f"{label:36s}" + "".join(f"{value:14.4f}" for value in values) + change + " " + note)
    lines += [f"{name:36s}{value:14.6g}" for name, value in result.get("difference", {}).items() if isinstance(value, float)]
    lines += [f"{name}: no fit finished" for name in result["runs"] if name not in names]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("commits", nargs="*", default=["HEAD", BASELINE], help="one or two commits; the second is the reference")
    parser.add_argument("--size", choices=tuple(SIZES), default="small")
    parser.add_argument("--trait", choices=("quantitative", "binary", "both"), default="both")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--limit", type=float, default=1800, help="seconds after which a fit is stopped and reported as unfinished")
    parser.add_argument("--out", type=Path, help="also write every number to this JSON file")
    arguments = parser.parse_args()
    if len(arguments.commits) > 2:
        parser.error("give one or two commits")
    traits = ("quantitative", "binary") if arguments.trait == "both" else (arguments.trait,)
    with tempfile.TemporaryDirectory(prefix="svpgs-bench.", ignore_cleanup_errors=True) as scratch:
        root = Path(scratch)
        started = time.perf_counter()
        cohorts = {name: simulate(SIZES[name], arguments.seed, root / name) for name in dict.fromkeys(["tiny", arguments.size])}
        print(f"simulated in {time.perf_counter() - started:.0f} s: {json.dumps(cohorts[arguments.size])}", flush=True)
        commits = [Commit(name, root) for name in arguments.commits]
        if len({commit.name for commit in commits}) < len(commits):
            parser.error("the two commits are the same")
        for commit in commits:
            for name in cohorts:
                (commit.tree / f"{name}.store").mkdir()
                step = commit.run("store", root / name, commit.tree / f"{name}.store")
                print(f"{commit.name} wrote the {name} store in {step['seconds']:.1f} s", flush=True)
        for trait in traits:
            compare(commits, root / "tiny", trait, 1, root, arguments.limit)
        results = [compare(commits, root / arguments.size, trait, arguments.repeats, root, arguments.limit) for trait in traits]
        if arguments.out:
            arguments.out.write_text(json.dumps({"cohort": cohorts[arguments.size], "results": results}, indent=1))
        print("\n\n".join(table(result) for result in results), flush=True)


if __name__ == "__main__":
    main()
