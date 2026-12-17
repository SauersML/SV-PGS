"""Speed, memory, accuracy and calibration of two commits on one simulated cohort, on one machine.

    uv run --with msprime python -m benchmarks.compare_commits --size small [COMMIT [BASELINE]]

Each commit's package fits the cohort (``benchmarks/simulate.py``) and scores new people, each step in a process of its
own, in the order A B B A. A first run on the tiny cohort compiles the kernels and is not counted. A quantitative
fit of an older commit runs over the summary band or the samples, whichever it expects to be cheaper; here it is asked for the
samples, the only way a newer commit has. Phases nest, so their seconds do not add up. An r2 is beyond the covariates, and negative for a score
that points the wrong way. Right are a calibration slope of 1 and an intercept of 0. Accuracy is the first repeat's; its
standard errors cover the test people, not another cohort or trait, which needs other seeds. The command ends with
status 1 if a fit failed, reached the limit, took another route than asked or left a person without a finite score.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.stats import norm

from all_of_us.held_out_comparison import auc_components, logistic_recalibration_coefficients, residualized
from benchmarks import profile_log
from benchmarks.simulate import SIZES

BASELINE = "58517c3"
RUNNER = "benchmarks/run_commit.py"
ROUTE = re.compile(r"a pass costs .*: (?:the curvature's solves )?(.*?)(?: route)?$", re.M)
REFIT = re.compile(r"fitted again (?:alone )?on the sample route")
REPOSITORY = Path(__file__).resolve().parents[1]
THREADS = ("OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")
BOOTSTRAPS = 200
INTERVAL = 0.90


def git(*arguments: str) -> str:
    return subprocess.run(["git", "-C", str(REPOSITORY), *arguments], check=True, capture_output=True, text=True).stdout.strip()


class Unfinished(RuntimeError):
    """A step ran into the time limit."""


def family(process: int) -> list[Path]:
    """The /proc folders of a process and its descendants."""
    folders, pending = [], [process]
    while pending:
        folders.append(Path(f"/proc/{pending.pop()}"))
        try:
            for thread in (folders[-1] / "task").iterdir():
                pending += map(int, (thread / "children").read_text().split())
        except (FileNotFoundError, ProcessLookupError):  # it ended meanwhile
            continue
    return folders


def resident_gb(folders: list[Path]) -> float:
    """The memory of these processes now, shared pages counted once."""
    total = 0
    for folder in folders:
        try:
            total += int(re.search(r"^Pss:\s+(\d+)", (folder / "smaps_rollup").read_text(), re.MULTILINE)[1])
        except (FileNotFoundError, ProcessLookupError):
            continue
    return total / 1e6


def measured(command: list[str], log: Path, folder: Path, environment: dict[str, str], limit: float | None = None) -> tuple[dict[str, float], str]:
    """Run ``command`` in ``folder``, for at most ``limit`` seconds: its seconds, its peak GB and what it printed. The
    peak is the kernel's for its largest process or, where it starts others, that of all together, read every half second.
    The kernel's starts from the caller's own peak, so a caller must stay small."""
    peaks, ended = [0.0], threading.Event()

    def watch(process: int) -> None:
        while not ended.wait(0.5):
            if len(folders := family(process)) > 1:
                peaks.append(resident_gb(folders))

    started = time.perf_counter()
    with open(log, "w") as handle:
        process = subprocess.Popen(command, stdout=handle, stderr=handle, cwd=folder, env=environment, start_new_session=True)
        watcher = threading.Thread(target=watch, args=(process.pid,))
        stop = threading.Timer(limit or threading.TIMEOUT_MAX, os.killpg, (process.pid, signal.SIGKILL))
        watcher.start()
        stop.start()
        try:
            _, status, usage = os.wait4(process.pid, 0)
        except BaseException:
            os.killpg(process.pid, signal.SIGKILL)
            raise
        finally:
            stop.cancel()
            ended.set()
            watcher.join()
    seconds, text = time.perf_counter() - started, log.read_text()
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
        self.tree = root.resolve() / self.name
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
        self.python, self.python_version = subprocess.run(["uv", "run", "-q", "--no-sync", "--project", str(REPOSITORY), "python", "-c", "import platform, sys; print(sys.executable); print(platform.python_version())"],
                                                          check=True, capture_output=True, text=True).stdout.splitlines()
        if (self.tree / "uv.lock").read_bytes() != (REPOSITORY / "uv.lock").read_bytes():
            environment = self.tree / "environment"
            # The same Python: on another one the locked NumPy may have no wheel, and one built here multiplies many times slower.
            subprocess.run(["uv", "sync", "-q", "--frozen", "--no-install-project", "--python", self.python_version, "--project", str(self.tree)], check=True,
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

    def run(self, step: str, cohort: Path, work: Path, *arguments: str, limit: float | None = None) -> dict:
        """Run one step in a process of its own, which starts in the commit's folder: its seconds, its peak GB, its logged
        phases' seconds, the routes its log names and how many band fits were fitted again on the samples."""
        result, text = measured([self.python, str(self.runner), step, str(cohort.resolve()), str(work.resolve()), *arguments], work / f"{step}.log", self.tree, self.environment, limit)
        phases: dict[str, float] = {}
        for phase in profile_log.parse(text.splitlines()).phases:
            phases[phase.name] = phases.get(phase.name, 0.0) + phase.seconds
        return {**result, "phases": phases, "routes": ["band" if "band" in route and route != "take no band" else "samples" for route in ROUTE.findall(text)], "refits": len(REFIT.findall(text))}


@contextmanager
def said(where: str) -> Iterator[None]:
    """An error from inside says ``where`` it was."""
    try:
        yield
    except ValueError as error:
        error.add_note(where)
        raise


def beyond(covariates: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``values`` less their least-squares fit on the intercept and the covariates."""
    return residualized(values, np.column_stack([np.ones(values.size), covariates]))


def score_beyond(covariates: np.ndarray, score: np.ndarray) -> np.ndarray:
    """``score`` beyond the covariates; zero where what is left is only rounding, as for a constant score. A score that isn't a number for everybody is an error, not a score of nothing."""
    if not np.isfinite(score).all():
        raise ValueError(f"the score isn't a number for {np.count_nonzero(~np.isfinite(score))} of {score.size} people")
    left = beyond(covariates, score)
    return left if np.linalg.norm(left) > np.sqrt(np.finfo(np.float64).eps) * np.linalg.norm(score) else np.zeros(score.size)


def recalibration(outcome: np.ndarray, predictor: np.ndarray) -> tuple[float, float]:
    """The logistic intercept and slope of a binary outcome on ``predictor``, whose slope is 0 where it is constant. Both
    are nan where there are none, as when it separates the outcomes, so that one such fit does not end the comparison."""
    try:
        intercept, slope = logistic_recalibration_coefficients(predictor, outcome)
    except ValueError:
        return float("nan"), float("nan")
    return float(intercept), float(slope)


def kind_of(outcome: np.ndarray) -> str:
    """A trait of zeros and ones is binary."""
    return "binary" if np.isin(outcome, (0, 1)).all() else "quantitative"


def trait_of(cohort: Path, trait: str) -> tuple[str, np.ndarray, np.ndarray | None, np.ndarray]:
    """The trait's kind, and the test people's outcome, genetic value and covariates. A cohort of many traits has a
    genetic value ``genetic_<trait>`` for each. A measured trait has none that is known."""
    people, traits = np.load(cohort / "people.npz"), np.load(cohort / "traits.npz")
    test, known = ~people["training"], next((name for name in (f"genetic_{trait}", "genetic") if name in traits), None)
    return kind_of(traits[trait]), traits[trait][test], None if known is None else traits[known][test], people["covariates"][test]


def log_densities(trait: str, outcome: np.ndarray, scores: dict) -> np.ndarray | None:
    """The log predictive density of each test person's outcome; None where the method makes no such prediction."""
    if trait == "binary" and "predictive_mean" in scores:
        mean = scores["predictive_mean"]
        return np.where(outcome == 1, np.log(mean), np.log1p(-mean))
    if trait == "quantitative" and "predictive_variance" in scores:
        return norm.logpdf(outcome, scores["predictive_mean"], np.sqrt(scores["predictive_variance"]))
    return None


def accuracy(trait: str, outcome: np.ndarray, genetic: np.ndarray | None, covariates: np.ndarray, score: np.ndarray, log_density: np.ndarray | None) -> dict[str, float]:
    """The AUC and every r2 are of the score beyond the covariates; the log density is of the whole prediction. An r2 is
    negative for a score that points the wrong way, so that chance alone gives 0 on average and not more."""
    result = {}
    residual, predicted = beyond(covariates, outcome), score_beyond(covariates, score)
    constant = not predicted.any()
    if trait == "binary":
        result["auc"] = auc_components(outcome, predicted).auc
    else:
        along = residual @ predicted
        result["r2"] = 0.0 if constant else float(along * abs(along) / (predicted @ predicted) / ((outcome - outcome.mean()) ** 2).sum())
    if genetic is not None:
        correlation = 0.0 if constant else np.corrcoef(beyond(covariates, genetic), predicted)[0, 1]
        result["genetic_r2"] = float(correlation * abs(correlation))
    if log_density is not None:
        result["log_density"] = float(log_density.mean())
    return result


def evaluate(cohort: Path, trait: str, scores: dict) -> dict[str, float]:
    (kind, outcome, genetic, covariates), score = trait_of(cohort, trait), scores["genetic_mean"]
    result = accuracy(kind, outcome, genetic, covariates, score, log_densities(kind, outcome, scores))
    if kind == "binary" and "predictive_mean" in scores:
        mean = scores["predictive_mean"]
        result["calibration_intercept"], result["calibration_slope"] = recalibration(outcome, np.log(mean) - np.log1p(-mean))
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
    """How far apart two fits' scores are, and their accuracy differences with bootstrap standard errors."""
    kind, outcome, genetic, covariates = trait_of(cohort, trait)
    change, scale = new["genetic_mean"] - old["genetic_mean"], old["genetic_mean"].std()
    densities = [log_densities(kind, outcome, scores) for scores in (new, old)]

    def gains(rows: np.ndarray) -> dict[str, float]:
        first, second = (accuracy(kind, outcome[rows], None if genetic is None else genetic[rows], covariates[rows], scores["genetic_mean"][rows], None if density is None else density[rows])
                         for scores, density in zip((new, old), densities))
        return {name: first[name] - second[name] for name in first if name in second}

    rng = np.random.default_rng(0)
    draws = [list(gains(rng.integers(outcome.size, size=outcome.size)).values()) for _ in range(BOOTSTRAPS)]
    gained = gains(np.arange(outcome.size))
    return {
        "score_correlation": float(np.corrcoef(new["genetic_mean"], old["genetic_mean"])[0, 1]),
        "score_rms_change_sd": float(np.sqrt((change**2).mean()) / scale), "score_largest_change_sd": float(np.abs(change).max() / scale),
        **({"variance_largest_relative_change": float(np.abs(new["genetic_variance"] / old["genetic_variance"] - 1).max())} if "genetic_variance" in new and "genetic_variance" in old else {}),
        "gains": gained, "standard_errors": dict(zip(gained, np.std(draws, axis=0, ddof=1).tolist())),
    }


def read_scores(file: Path, people: int) -> dict[str, np.ndarray]:
    """One trait's scores of the test people. Anything but one finite number for each of them is an error, except the variances of
    a fit that did not converge: they are NaN for everyone and left out, so its table has no density and no coverage."""
    with np.load(file) as arrays:
        scores = {name: values for name, values in arrays.items() if values.ndim == 2 and not (name.endswith("_variance") and values.size and np.isnan(values).all())}
    if "genetic_mean" not in scores:
        raise ValueError(f"{file.name} has no genetic_mean")
    for name, values in scores.items():
        if values.shape != (people, 1) or not np.isfinite(values).all():
            raise ValueError(f"{name} has shape {values.shape} for {people} people and one trait, {np.isfinite(values).sum()} of its values finite")
    return {name: values[:, 0] for name, values in scores.items()}


def record(out: Path | None, row: dict) -> None:
    """Add one line of JSON to ``out`` at once, so that a comparison that is stopped keeps what it has."""
    if out:
        with open(out, "a") as handle:
            handle.write(json.dumps(row) + "\n")


def compare(commits: list[Commit], cohort: Path, trait: str, routes: tuple[str, ...], repeats: int, root: Path, limit: float, out: Path | None = None) -> dict:
    """Fit and score ``trait`` with every commit on every route ``repeats`` times, in turns, and collect what the tables
    show. A fit that fails, reaches ``limit`` seconds or gives no usable scores is a fault and is left out."""
    arms = {f"{commit.name} {route}": (commit, route) for route in routes for commit in commits}
    runs: dict[str, list[dict]] = {arm: [] for arm in arms}
    scores: dict[str, list[dict]] = {arm: [] for arm in arms}
    accuracies: dict[str, dict[str, float]] = {}
    people, faults = int((~np.load(cohort / "people.npz")["training"]).sum()), []
    for repeat in range(repeats):
        for arm in list(arms)[:: -1 if repeat % 2 else 1]:
            commit, route = arms[arm]
            work = Path(tempfile.mkdtemp(prefix=f"{commit.name}.{trait}.", dir=root))
            (work / "store").symlink_to(root / commit.name / f"{cohort.name}.store" / "store")
            name = f"{cohort.name} {trait} {arm} repeat {repeat + 1}"
            try:
                steps = {"fit": commit.run("fit", cohort, work, trait, route, limit=limit), "score": commit.run("score", cohort, work, trait, limit=limit)}
                logged = steps["fit"]["routes"]
                if trait == "quantitative" and route != "free" and set(logged or ["samples"]) != {route}:  # a log without one had no choice
                    raise ValueError(f"the fit's log names the routes {logged}")
                found = read_scores(work / "scores.npz", people)
            except (RuntimeError, ValueError, OSError) as error:
                faults.append(name)
                record(out, {"fault": name, "error": str(error)})
                print(f"FAULT: {name}: {error}", flush=True)
                continue
            runs[arm].append(steps)
            scores[arm].append(found)
            measures = evaluate(cohort, trait, found)
            accuracies.setdefault(arm, measures)
            record(out, {"cohort": cohort.name, "trait": trait, "commit": commit.sha, "route": route, "repeat": repeat + 1, **steps, "accuracy": measures})
            print(f"{name}: fit {steps['fit']['seconds']:.1f} s, {steps['fit']['peak_gb']:.2f} GB, routes {logged}, {steps['fit']['refits']} fitted again on the samples", flush=True)
    finished = [arm for arm in arms if runs[arm]]
    for arm in finished:
        means = [score["genetic_mean"] for score in scores[arm]]
        if len(means) > 1:
            accuracies[arm]["repeats_differ_by_sd"] = float(max(np.sqrt(((mean - means[0]) ** 2).mean()) for mean in means) / means[0].std())
    differences = {}
    for new, old in itertools.combinations(finished, 2):
        if (new.split()[0] == old.split()[0]) != (new.split()[1] == old.split()[1]):
            differences[f"{new} less {old}"] = difference(cohort, trait, scores[new][0], scores[old][0])
            record(out, {"cohort": cohort.name, "trait": trait, "difference": f"{new} less {old}", **differences[f"{new} less {old}"]})
    return {"trait": trait, "runs": {arm: runs[arm] for arm in finished}, "accuracy": {arm: accuracies[arm] for arm in finished}, "differences": differences, "faults": faults}


def grid(heads: list[list[str]], rows: list[tuple[str, list[float | None], str]]) -> list[str]:
    """Lines of right-aligned columns under ``heads``; ``-`` where a column has no such value."""
    lines = [f"{head[0]:36s}" + "".join(f"{name:>12s}" for name in head[1:]) for head in heads]
    return lines + [f"{label:36s}" + "".join(f"{'-':>12s}" if value is None else f"{value:12.5g}" for value in values) + note for label, values, note in rows]


def table(result: dict) -> str:
    """The comparison as text: a column for each commit and route, then a column for each difference."""
    runs, arms = result["runs"], list(result["runs"])
    if not arms:
        return f"{result['trait']}: no fit finished"
    best = [min(runs[arm], key=lambda steps: steps["fit"]["seconds"]) for arm in arms]
    repeats = " | ".join(" ".join(f"{steps['fit']['seconds']:.0f}" for steps in runs[arm]) for arm in arms)
    peaks = [max(steps["fit"]["peak_gb"] for steps in runs[arm]) for arm in arms]
    rows: list[tuple[str, list[float | None], str]] = [("fit seconds", [steps["fit"]["seconds"] for steps in best], f"  (every repeat: {repeats})")]
    rows += [(f"  {phase}", [steps["fit"]["phases"].get(phase) for steps in best], "") for phase in dict.fromkeys(phase for steps in best for phase in steps["fit"]["phases"])]
    rows += [("fit peak GB", peaks, ""), ("fitted again on the samples", [max(steps["fit"]["refits"] for steps in runs[arm]) for arm in arms], ""),
             ("score seconds", [min(steps["score"]["seconds"] for steps in runs[arm]) for arm in arms], ""),
             ("score peak GB", [max(steps["score"]["peak_gb"] for steps in runs[arm]) for arm in arms], "")]
    rows += [(measure, [result["accuracy"][arm].get(measure) for arm in arms], "") for measure in dict.fromkeys(measure for arm in arms for measure in result["accuracy"][arm])]
    lines = grid([[result["trait"], *(arm.split()[0] for arm in arms)], ["", *(arm.split()[1] for arm in arms)]], rows)
    if differences := result["differences"]:
        pairs = [[arms.index(arm) for arm in name.split(" less ")] for name in differences]
        rows = [("fit seconds, ratio", [best[new]["fit"]["seconds"] / best[old]["fit"]["seconds"] for new, old in pairs], ""),
                ("fit peak GB, ratio", [peaks[new] / peaks[old] for new, old in pairs], "")]
        for measure in dict.fromkeys(measure for each in differences.values() for measure in each["gains"]):
            rows += [(measure, [each["gains"].get(measure) for each in differences.values()], ""), ("  its standard error", [each["standard_errors"].get(measure) for each in differences.values()], "")]
        rows += [(measure, [each.get(measure) for each in differences.values()], "") for measure in dict.fromkeys(name for each in differences.values() for name in each if name.endswith("_sd") or name in ("score_correlation", "variance_largest_relative_change"))]
        lines += ["", *grid([["differences", *(f"({index + 1})" for index in range(len(pairs)))]], rows), *(f"({index + 1}) {name}" for index, name in enumerate(differences))]
    return "\n".join(lines)


def machine() -> str:
    """The processors and threads every fit gets. How many BLAS threads are fastest depends on the cohort's size."""
    return ", ".join([f"{len(os.sched_getaffinity(0))} processors", *(f"{name} {os.environ.get(name, 'not set')}" for name in THREADS)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("commits", nargs="*", default=["HEAD", BASELINE], help="one or two commits; the second is the reference")
    parser.add_argument("--size", choices=tuple(SIZES), default="small")
    parser.add_argument("--trait", choices=("quantitative", "binary", "both"), default="both")
    parser.add_argument("--route", choices=("both", "samples", "band", "free"), default="samples", help="the route of a quantitative fit of an older commit; free leaves it to the fit")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--limit", type=float, default=1800, help="seconds after which a fit is stopped and reported as unfinished")
    parser.add_argument("--out", type=Path, help="also add every number to this file, one line of JSON a fit")
    arguments = parser.parse_args()
    if len(arguments.commits) > 2:
        parser.error("give one or two commits")
    traits = ("quantitative", "binary") if arguments.trait == "both" else (arguments.trait,)
    routes = {"quantitative": ("band", "samples") if arguments.route == "both" else (arguments.route,), "binary": ("samples",)}
    with tempfile.TemporaryDirectory(prefix="svpgs-bench.", ignore_cleanup_errors=True) as scratch:
        root = Path(scratch)
        started = time.perf_counter()
        sizes = list(dict.fromkeys(["tiny", arguments.size]))
        for name in sizes:  # in processes of their own: a fit's measured peak starts from this process's
            subprocess.run([sys.executable, "-m", "benchmarks.simulate", name, str(arguments.seed), str(root / name)], check=True, cwd=REPOSITORY)
        cohort = json.loads((root / arguments.size / "summary.json").read_text())
        record(arguments.out, {"simulated": cohort, "machine": machine()})
        print(f"simulated in {time.perf_counter() - started:.0f} s: {json.dumps(cohort)}", flush=True)
        commits = [Commit(name, root) for name in arguments.commits]
        if len({commit.name for commit in commits}) < len(commits):
            parser.error("the two commits are the same")
        for commit in commits:
            for name in sizes:
                (commit.tree / f"{name}.store").mkdir()
                step = commit.run("store", root / name, commit.tree / f"{name}.store")
                print(f"{commit.name} wrote the {name} store in {step['seconds']:.1f} s", flush=True)
        warm = [compare(commits, root / "tiny", trait, routes[trait], 1, root, arguments.limit) for trait in traits]
        results = [compare(commits, root / arguments.size, trait, routes[trait], arguments.repeats, root, arguments.limit, arguments.out) for trait in traits]
        print("\n\n".join([machine(), *(table(result) for result in results)]), flush=True)
        if faults := [fault for result in (*warm, *results) for fault in result["faults"]]:
            sys.exit("FAULTS: " + "; ".join(faults))


if __name__ == "__main__":
    main()
