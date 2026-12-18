"""Do the posterior's intervals hold? Effects are drawn from the prior, a fit sees the trait, and its intervals meet the truth.

If effects are drawn from the prior and the posterior is exact, a 90% interval holds the true effect in 90% of the draws,
whatever the prior and however little the data say. So every shortfall below comes from the approximation or from what the fit
learned, and not from an unlucky trait.

    uv run python benchmarks/correctness.py fits OUT --methods bound=HEAD corrected_bound=HEAD true_variance=HEAD averaged=HEAD best_variance=HEAD --draws 0 100
    uv run python benchmarks/correctness.py predicted OUT
    uv run python benchmarks/correctness.py fits OUT --methods exact=COMMIT true_prior=COMMIT package=COMMIT --draws 0 100 --at-once 8

``fits``       Each draw by each method. ``exact`` samples the posterior under the true prior and noise (``gibbs.py``; quantitative
               traits): it checks this file. ``true_prior`` is the package with the prior the effects were drawn from. The names in
               ``THEORY`` are closed forms for settings where every record has a normal effect. Under any other name the package
               learns its own prior. Each package is unpacked from its commit and fits in processes of its own; the methods of a draw
               follow each other on the same cores. A row is written as its fit ends, and a second start leaves it out.
``predicted``  ``predicted.tsv`` from the closed forms' rows, before the package has fitted anything.

``python -m benchmarks.summarize correctness`` makes the tables; the standard errors are over the draws, since the people of one draw
share its effects."""
from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import os
import platform
import resource
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from typing import NamedTuple
from unittest.mock import patch

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit, ndtri

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import profile_log  # noqa: E402
from benchmarks.summarize import FITS, PREDICTED, mean_error, read_table, table_text  # noqa: E402

SEED = 20261216
RECORDS, BLOCK, TRAINED, SCORED = 600, 10, 1000, 500
LATENT_CORRELATION = {"none": 0.0, "strong": 0.98}
FREQUENCY_POWER = -0.38  # an effect's variance per allele goes as Var(genotype)^power
RARE = (0.005, 0.02)  # the frequencies of a third of the blocks
SV_FOLD = 4.0  # and is this much larger for a structural variant,
SV_EVERY = 1  # of which every block with this distance to the next has one
NODES = np.arange(-40.0, 1.0, 10.0)  # log variances, evenly spaced as the fit's lattice must be; the first is no effect
COVERAGE, HALF_WIDTH = 0.9, float(ndtri(0.95))
SECONDS_PER_FIT = 900
STRONGEST = 10


class Setting(NamedTuple):
    ld: str
    causal: float
    heritability: float
    """Of the trait, or of the logit's logistic noise where there are cases."""
    cases: float | None = None

    def __str__(self) -> str:
        return f"{self.ld}_ld_{self.causal:g}_causal_h{self.heritability:g}" + (f"_cases_{self.cases:g}" if self.cases else "")


QUANTITATIVE = [Setting(ld, causal, h2) for ld, causal, h2 in itertools.product(("none", "strong"), (1.0, 0.05), (0.05, 0.2))]
YES_NO = [Setting("strong", causal, 0.2, cases) for causal, cases in itertools.product((1.0, 0.05), (0.3, 0.05))]
SETTINGS = {str(setting): setting for setting in (*QUANTITATIVE, *YES_NO)}
MEASURES = ("people_variance", "people_interval", "people_error", "error_ratio", "sv", "rare", "common", "strongest", "learned_variance", "noise", "chains")
"""The columns of ``fits.tsv`` that are this experiment's own."""
THEORY = {
    "true_variance": (None, "independent", None), "averaged": ("average", "exact", "true_prior"), "bound": ("bound", "independent", "package"),
    "corrected_bound": ("evidence", "independent", "corrected"), "best_variance": ("evidence", "exact", None),
}
"""Method -> what the prior variance and the noise maximize (None: the true ones are given; "average": nothing, all of them count), whether the posterior is the exact one or
treats the records as independent, and whose rows it predicts. ``best_variance`` is as good as a fit can be that has to learn."""


class Draw(NamedTuple):
    dosage: np.ndarray  # records x (trained, then scored) people
    covariates: np.ndarray
    trait: np.ndarray
    normal_trait: np.ndarray  # the trait; for a yes/no one a normal trait with the same effects and as much information
    effects: np.ndarray  # per allele
    log_scale: np.ndarray
    nodes: np.ndarray
    weights: np.ndarray
    is_sv: np.ndarray
    is_rare: np.ndarray
    noise: float  # the trait's, or the logit's at the case share
    seed: int


def drawn(setting: Setting, seed: int, extra: Callable[[np.ndarray], np.ndarray] | None = None) -> Draw:
    """One data set: people, a prior whose level gives the expected heritability, effects from it, and their trait. ``extra``: what else
    is in the records' log variances per allele, from their genotypes' variances."""
    people = np.random.default_rng([SEED, seed])
    blocks, count = RECORDS // BLOCK, TRAINED + SCORED
    rare = np.arange(blocks) % 3 == 0
    frequency = np.where(rare, people.uniform(*RARE, blocks), people.uniform(0.05, 0.5, blocks)).repeat(BLOCK)
    is_sv = np.zeros(RECORDS, dtype=bool)
    is_sv[(np.arange(blocks) * BLOCK + people.integers(BLOCK, size=blocks))[::SV_EVERY]] = True
    shared, dosage = LATENT_CORRELATION[setting.ld], np.zeros((RECORDS, count))
    for _haplotype in range(2):
        latent = np.sqrt(shared) * people.standard_normal((blocks, count)).repeat(BLOCK, axis=0) + np.sqrt(1.0 - shared) * people.standard_normal((RECORDS, count))
        dosage += latent < ndtri(frequency)[:, None]
    covariates = np.column_stack([np.ones(count), people.integers(2, size=count)]).astype(np.float64)
    variance = 2.0 * frequency * (1.0 - frequency)
    log_scale = FREQUENCY_POWER * np.log(variance) + np.log(SV_FOLD) * is_sv + (0.0 if extra is None else extra(variance))
    genetic_variance = setting.heritability if setting.cases is None else np.pi**2 / 3.0 * setting.heritability / (1.0 - setting.heritability)
    level = np.log(genetic_variance / (setting.causal * np.sum(variance * np.exp(log_scale))))
    weights = np.zeros(NODES.size)
    weights[[0, -1]] = 1.0 - setting.causal, setting.causal
    effect = np.random.default_rng([SEED, seed, 1])
    node = np.where(effect.random(RECORDS) < setting.causal, NODES[-1], NODES[0])
    effects = effect.standard_normal(RECORDS) * np.exp(0.5 * (node + log_scale + level))
    value = effects @ (dosage - 2.0 * frequency[:, None]) + 0.2 * covariates[:, 1]
    noise = np.random.default_rng([SEED, seed, 2])
    spread = 1.0 - setting.heritability if setting.cases is None else 1.0 / (setting.cases * (1.0 - setting.cases))
    trait = normal_trait = value + np.sqrt(spread) * noise.standard_normal(count)
    if setting.cases is not None:
        intercept = brentq(lambda shift: expit(value + shift).mean() - setting.cases, -50.0, 50.0)
        trait = (noise.random(count) < expit(value + intercept)).astype(np.float64)
    return Draw(dosage, covariates, trait, normal_trait, effects, log_scale, NODES + level, np.tile(weights, (2, 1)), is_sv, rare.repeat(BLOCK), spread, seed)


def standardized(draw: Draw) -> tuple[np.ndarray, np.ndarray]:
    """Every record less its training mean over its training standard deviation, and that deviation. A record that does not
    vary in training stays zero."""
    training = draw.dosage[:, :TRAINED]
    scale = training.std(axis=1)
    return (draw.dosage - training.mean(axis=1)[:, None]) / np.where(scale > 0.0, scale, np.inf)[:, None], scale


def beyond_covariates(draw: Draw, values: np.ndarray) -> np.ndarray:
    basis = np.linalg.qr(draw.covariates[:TRAINED])[0]
    return values - (values @ basis) @ basis.T


def inside(true: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """Whether each true value [quantities] lies in the 90% interval of its posterior draws [quantities, K], whatever the quantity
    is: an effect, a person's score, a kind of record's share of the variance. The interval runs between the quantiles at ranks
    p (K + 1), which hold a further draw of the same law in 90% for every K; plain quantiles of 64 draws hold it in 87% only."""
    low, high = np.quantile(draws, [0.5 * (1.0 - COVERAGE), 0.5 * (1.0 + COVERAGE)], axis=1, method="weibull")
    return (true >= low) & (true <= high)


def stated(true: np.ndarray, mean: np.ndarray, deviation: np.ndarray) -> tuple[float, float | None]:
    """A mean and a standard deviation per quantity, from any source, against the true values: the share within 1.64 standard
    deviations, and the root mean square error over the root mean square deviation, 1 where the errors are as large as stated.
    The share is 90% for an exact posterior only where that is close to normal, as a person's score is and one of few effects isn't."""
    error, claimed = true - mean, float(np.sqrt(np.square(deviation).mean()))
    return float((np.abs(error) <= HALF_WIDTH * deviation).mean()), float(np.sqrt(np.square(error).mean())) / claimed if claimed > 0.0 else None


def judged(draw: Draw, mean: np.ndarray, draws: np.ndarray) -> dict:
    """The share of true values inside the 90% intervals. ``mean`` [records] and ``draws`` [records, K] of the posterior are effects
    per allele. ``people_variance`` takes the score's mean and 1.64 standard deviations, as a user of the variance does.

    A record without an effect has one of about e^-20, and would lie inside or outside by the size of the smallest variance on a
    method's lattice. So the true effects and every draw each get a normal number of their own added, a tenth of what the trait's
    noise alone leaves open about the record. That keeps the test exact: the true effect stays one more draw of an exact posterior."""
    varies = draw.dosage[:, :TRAINED].std(axis=1) > 0.0
    centred = draw.dosage[:, TRAINED:] - draw.dosage[:, :TRAINED].mean(axis=1)[:, None]

    deviations = draws - mean[:, None]
    true, score, spread = draw.effects @ centred, mean @ centred, centred.T @ deviations
    people_variance, error_ratio = stated(true, score, np.sqrt(np.square(spread).mean(axis=1)))
    size = np.sqrt((np.square(mean) + np.square(deviations).mean(axis=1)) * draw.dosage[:, :TRAINED].var(axis=1))
    strongest = np.zeros(RECORDS, dtype=bool)
    strongest[np.argsort(size)[-STRONGEST:]] = True
    blur = 0.1 * np.sqrt(draw.noise / (TRAINED * np.where(varies, draw.dosage[:, :TRAINED].var(axis=1), np.inf)))
    added = np.random.default_rng([SEED, draw.seed, 3])
    blurred = draw.effects + blur * added.standard_normal(RECORDS)
    held, product = inside(blurred, draws + blur[:, None] * added.standard_normal(draws.shape)), np.cov(true, score)
    groups = {"sv": draw.is_sv, "rare": draw.is_rare & ~draw.is_sv, "common": ~draw.is_rare & ~draw.is_sv, "strongest": strongest}
    return {
        "r2": float(product[0, 1] ** 2 / (product[0, 0] * product[1, 1])) if product[1, 1] > 0.0 else 0.0,
        "slope": float(product[0, 1] / product[1, 1]) if product[1, 1] > 0.0 else None,
        "people_interval": float(inside(true, score[:, None] + spread).mean()), "people_variance": people_variance, "error_ratio": error_ratio,
        "people_error": float(np.sqrt(np.square(true - score).mean() / np.square(true).mean())),
        **{name: float(held[members & varies].mean()) for name, members in groups.items()},
    }


def exact(draw: Draw) -> dict:
    """The posterior under the true prior and noise, sampled; the covariates' effects have a flat prior. ``chains`` is the spread of
    the four chains' mean scores over the posterior's own standard deviation."""
    from benchmarks import gibbs

    genotypes, scale = standardized(draw)
    kept = scale > 0.0
    training = beyond_covariates(draw, genotypes[kept, :TRAINED])
    used = [0, -1] if draw.weights[0, 0] > 0.0 else [-1]
    variance = np.square(scale[kept])[:, None] * np.exp(draw.nodes[used] + draw.log_scale[kept, None])
    found = gibbs.sample(
        training @ training.T, training @ draw.trait[:TRAINED], draw.noise, np.log(draw.weights[:1, used]), np.zeros(int(kept.sum()), dtype=np.int64), variance, sweeps=4000, seed=draw.seed,
    )
    mean, draws = np.zeros(RECORDS), np.zeros((RECORDS, found.draws.shape[0] * found.draws.shape[1]))
    mean[kept], draws[kept] = found.mean.mean(axis=0) / scale[kept], found.draws.reshape(-1, int(kept.sum())).T / scale[kept, None]
    scores, spread = found.mean @ genotypes[kept, TRAINED:], (found.draws.reshape(-1, int(kept.sum())) @ genotypes[kept, TRAINED:]).std(axis=0)
    return {**judged(draw, mean, draws), "converged": True, "chains": float(np.sqrt(scores.var(axis=0, ddof=1).mean() / np.square(spread).mean()))}


def closed_form(draw: Draw, maximized: str | None, posterior: str) -> dict:
    """The fit of a normal prior whose variance is the true one times a factor, with that factor and the noise learned from this draw.

    With Z the genotypes times their true prior standard deviations, G = Z Z' with eigenvalues l, and r the factor over the noise,
    the best noise at r is what is left, y'y - y'Z' (G + I / r)^-1 Z y, over the degrees of freedom m. The exact evidence then falls as
    m log(left) + sum log(1 + r l). The bound of independent records has the same mean and G's diagonal in place of l: their product is
    never smaller than the determinant, and the difference is what linked records cost. A yes/no trait's noise is given.

    ``maximized`` "average" takes no best factor but all, each as likely as the evidence and the package's prior make it, with the noise flat in its log: what chains that draw both
    have to find. That prior is one on the log odds of the heritability to expect, which over many records of normal effects are those of r trace(G) / m."""
    genotypes, scale = standardized(draw)
    kept = scale > 0.0
    root = np.exp(0.5 * (draw.log_scale[kept] + draw.nodes[-1]))
    weighted = (root * scale[kept])[:, None] * beyond_covariates(draw, genotypes[kept, :TRAINED])
    trait = beyond_covariates(draw, draw.normal_trait[:TRAINED])
    gram, freedom = weighted @ weighted.T, TRAINED - draw.covariates.shape[1]
    strength, directions = np.linalg.eigh(gram)
    strength, seen = np.maximum(strength, 0.0), directions.T @ (weighted @ trait)
    learns_noise, penalized = np.unique(draw.trait).size > 2, np.diag(gram) if maximized == "bound" else strength

    def left(ratio: float) -> float:
        return float(trait @ trait - np.sum(np.square(seen) / (1.0 / ratio + strength)))

    def loss(log_ratio: float) -> float:
        ratio = np.exp(log_ratio)
        return (freedom * np.log(left(ratio)) if learns_noise else left(ratio) / draw.noise) + float(np.sum(np.log1p(ratio * penalized)))

    random = np.random.default_rng([SEED, draw.seed, 4])
    normal = random.standard_normal((int(kept.sum()), 1000))
    ratio, noise, shares = np.array([1.0 / draw.noise]), draw.noise, np.ones(1)
    if maximized == "average":
        from sv_pgs.prior_average import HERITABILITY_MEDIAN_ODDS

        grid = np.arange(-12.0, 4.0, 0.02) - np.log(draw.noise)
        odds = grid + np.log(np.trace(gram) / freedom) - np.log(HERITABILITY_MEDIAN_ODDS)
        height = -0.5 * np.array([loss(place) for place in grid]) - 0.5 * np.square(odds / 2.0)
        ratio, weights = np.exp(grid), np.exp(height - height.max())
        shares = weights / weights.sum()
    elif maximized is not None:
        grid = np.arange(-12.0, 4.0, 0.1) - np.log(draw.noise)
        best = grid[np.argmin([loss(place) for place in grid])]
        ratio = np.exp([minimize_scalar(loss, bounds=(best - 0.1, best + 0.1), method="bounded").x])
        noise = left(ratio[0]) / freedom if learns_noise else draw.noise
    shrunk = seen[:, None] / (strength[:, None] + 1.0 / ratio)  # [directions, factors]
    drawn_at, noises = np.zeros(normal.shape[1], dtype=np.int64), np.full(normal.shape[1], noise)
    if maximized == "average":
        drawn_at = random.choice(ratio.size, size=normal.shape[1], p=shares)
        if learns_noise:
            noises = np.array([left(ratio[at]) for at in drawn_at]) / random.chisquare(freedom, size=normal.shape[1])
    if posterior == "exact":
        spread = directions @ (np.sqrt(noises / (strength[:, None] + 1.0 / ratio[drawn_at])) * normal)
    else:
        spread = np.sqrt(noises / (np.diag(gram)[:, None] + 1.0 / ratio[drawn_at])) * normal
    mean, draws = np.zeros(RECORDS), np.zeros((RECORDS, normal.shape[1]))
    mean[kept], draws[kept] = root * (directions @ (shrunk @ shares)), root[:, None] * (directions @ shrunk[:, drawn_at] + spread)
    variance, noise = float(np.exp(np.mean(np.log(ratio[drawn_at] * noises)))), float(np.mean(noises))
    return {**judged(draw, mean, draws), "converged": True, "learned_variance": variance, "noise": noise / draw.noise if learns_noise else None}


@contextlib.contextmanager
def engine_log(columns: dict) -> Iterator[None]:
    """What the engine logs in this block goes to a file of its own, and from there into ``columns``: the seconds by part."""
    sys.stderr.flush()
    with tempfile.TemporaryFile("w+", errors="replace") as log:
        before = os.dup(2)
        os.dup2(log.fileno(), 2)
        try:
            yield
        finally:
            sys.stderr.flush()
            os.dup2(before, 2)
            os.close(before)
            log.seek(0)
            columns |= profile_log.row(log.read())


def by_the_package(draw: Draw, arm: str) -> dict:
    """The package's fit, with its own prior (``full``) or the true one (``oracle``)."""
    from benchmarks.prior_study import arms, traits
    from sv_pgs.config import VariantClass
    from sv_pgs.dosage_store import CODES_PER_DOSAGE

    kept: dict[str, np.ndarray] = {}

    def keep(scoring, _cohort) -> None:
        per_allele = CODES_PER_DOSAGE / np.asarray(scoring.signed_scales, dtype=np.float64)
        rows, count = np.asarray(scoring.store_rows), scoring.coefficients.size
        kept["mean"], kept["draws"] = np.zeros(RECORDS), np.zeros((RECORDS, scoring.posterior_draws.shape[1]))
        kept["mean"][rows] = scoring.coefficients * per_allele
        kept["draws"][rows] = scoring.posterior_draws.tile(0, count) * per_allele[:, None]

    kinds = np.array([VariantClass.SNV.value, VariantClass.DELETION.value])
    length = np.where(draw.is_sv, 1000, 1)
    position = 1 + 2000 * np.arange(RECORDS, dtype=np.int64)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        # The study reads a trait's kind from its folder's name. None of its scenarios is called this, so the truth stays as drawn: in log odds.
        trait = Path(folder) / f"correctness_h0_s{draw.seed}"
        trait.mkdir()
        np.savez(trait / "truth.npz", phenotype=draw.trait, log_scale=draw.log_scale, nodes=draw.nodes, weights=draw.weights, class_index=draw.is_sv.astype(np.int64))
        cohort = arms.Cohort(
            root=Path(folder), measurement="truth", codes=(draw.dosage * CODES_PER_DOSAGE).astype(np.uint8), quality=np.ones(RECORDS), covariates=draw.covariates,
            table={"class_names": kinds[draw.is_sv.astype(np.int64)], "class_index": draw.is_sv.astype(np.int64), "class_labels": np.array(["snv", "sv"])},
            variants={"pos": position, "ref_len": length, "alt_len": np.ones(RECORDS, dtype=np.int64), "cm": position / 1e6},
            training=np.arange(TRAINED), test=np.arange(TRAINED, TRAINED + SCORED), annotations={},
        )
        # Put back afterwards: other fits in this process score as they do elsewhere.
        with patch.object(traits, "FIT_ANNOTATIONS", ()), patch.object(arms, "engine_scores", keep):
            (result,) = arms.fit_arm(cohort, [trait], arm)
    meta = result["meta"]
    shown = {"converged": meta["certified"], "open_gain": meta["remaining_gain"], "noise": meta["noise_variance"] / draw.noise if np.unique(draw.trait).size > 2 else None, "note": "; ".join(meta["refusals"])[:200]}
    if not kept:
        return {**shown, "note": f"no score: {shown['note']}"}
    rows = result["rows"]
    true = result["genotype_variance"] * np.exp(draw.log_scale[rows]) * float(draw.weights[0] @ np.exp(draw.nodes))
    return {**shown, **judged(draw, kept["mean"], kept["draws"]), "learned_variance": float(result["prior_variance"].sum() / true.sum())}


def one(out: Path, setting: Setting, seeds: range, method: str, commit: str) -> None:
    """One method on a few draws in this process, with the package of the working directory."""
    sys.path.insert(0, os.getcwd())
    import sv_pgs

    if not Path(sv_pgs.__file__).resolve().is_relative_to(Path.cwd().resolve()):
        raise SystemExit(f"the package came from {sv_pgs.__file__}")
    path = out / "rows" / f"{setting}.{method}.{seeds.start}.jsonl"
    done = {json.loads(line)["seed"] for line in path.read_text().splitlines()} if path.exists() else set()

    def too_long(_signal, _frame):
        raise TimeoutError(f"no end after {SECONDS_PER_FIT} s")

    signal.signal(signal.SIGALRM, too_long)
    for seed in seeds:
        if seed in done:
            continue
        draw, began, parts = drawn(setting, seed), time.time(), {}
        signal.alarm(SECONDS_PER_FIT)
        try:
            if method in THEORY:
                found = closed_form(draw, *THEORY[method][:2])
            elif method == "exact":
                found = exact(draw)
            else:
                with engine_log(parts):
                    found = by_the_package(draw, "oracle" if method == "true_prior" else "full")
        except Exception as error:  # noqa: BLE001 - whatever ends a fit is its row, and the next ones go on
            found = {"note": f"no score: {type(error).__name__}: {error}"[:200]}
        signal.alarm(0)
        row = {
            "scenario": str(setting), "heritability": setting.heritability, "seed": seed, "method": method, "commit": commit[:8],
            "seconds": round(time.time() - began, 2), "peak_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), **parts, **found,
        }
        with path.open("a") as file:
            file.write(json.dumps(row) + "\n")


def unpacked(commit: str, folder: Path) -> Path:
    """The package at ``commit``; the benchmark's own modules stay those beside this file."""
    folder.mkdir()
    packed = subprocess.run(["git", "archive", commit, "sv_pgs"], stdout=subprocess.PIPE, check=True, cwd=Path(__file__).parents[1]).stdout
    subprocess.run(["tar", "-x", "-C", str(folder)], input=packed, check=True)
    return folder


def fits(out: Path, methods: dict[str, str], settings: list[Setting], draws: range, at_once: int) -> None:
    (out / "rows").mkdir(parents=True, exist_ok=True)
    named = ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "--verify"]
    methods = {method: subprocess.run([*named, f"{commit}^{{commit}}"], stdout=subprocess.PIPE, check=True, text=True).stdout.strip() for method, commit in methods.items()}
    cores = sorted(os.sched_getaffinity(0))
    share, lanes = len(cores) // at_once, Queue()
    for lane in range(at_once):
        lanes.put(cores[lane * share : (lane + 1) * share])
    threads = {name: "1" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")} | {"NUMBA_NUM_THREADS": str(share)}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch, ThreadPoolExecutor(at_once) as pool:
        trees = {commit: unpacked(commit, Path(scratch) / commit[:8]) for commit in dict.fromkeys(methods.values())}

        def few(part: tuple[int, Setting]) -> None:
            mine = lanes.get()
            for method, commit in methods.items():
                if method == "exact" and part[1].cases is not None or method in THEORY and part[1].causal < 1.0:
                    continue
                command = [sys.executable, os.path.abspath(__file__), "one", str(out), "--settings", str(part[1]), "--draws", str(part[0]), str(min(part[0] + 5, draws.stop)), "--methods", f"{method}={commit}"]
                with (out / "rows" / f"{part[1]}.{method}.{part[0]}.log").open("a") as log:
                    ended = subprocess.run(["taskset", "-c", ",".join(map(str, mine)), *command], cwd=trees[commit], env=os.environ | threads, stderr=log)
                if ended.returncode:
                    print(f"{log.name}: ended with {ended.returncode}, its other draws have no row", file=sys.stderr)
            lanes.put(mine)

        list(pool.map(few, itertools.product(range(draws.start, draws.stop, 5), settings)))
    processor = next((line.split(":")[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")), "")
    same = {"trained": "all", "people": TRAINED, "records": RECORDS, "variants": "all", "scored": "all", "cores": share, "tool": "SV-PGS", "python": platform.python_version(), "processor": processor}
    rows = [same | json.loads(line) for path in sorted((out / "rows").glob("*.jsonl")) for line in path.read_text().splitlines()]
    rows.sort(key=lambda row: (list(SETTINGS).index(row["scenario"]), row["seed"], row["method"]))
    for row in rows:
        row["converged"] = {True: "yes", False: "no"}.get(row.get("converged"), "")
    (out / "fits.tsv").write_text(table_text((*FITS, *MEASURES, *profile_log.ROW, "open_gain"), rows))
    for method in methods:
        mine = [row for row in rows if row["method"] == method]
        print(f"{method}: {sum(row.get('people_variance') is not None for row in mine)} of {len(mine)} fits gave a score", file=sys.stderr)
    print(tables(out)["coverage.tsv"])


def tables(folder: Path) -> dict[str, str]:
    """``coverage.tsv``: each setting, method and measure with its mean and median over the draws, beside what was predicted."""
    predicted = {(row["scenario"], row["what"], row["measure"]): row["predicted"] for row in read_table(folder / "predicted.tsv", PREDICTED)}
    draws: dict[tuple[str, str, str], list[float]] = {}
    for row in read_table(folder / "fits.tsv", (*FITS, *MEASURES)):
        for measure in MEASURES:
            draws.setdefault((row["scenario"], row["method"], measure), []).extend([float(row[measure])] if row[measure] else [])
    rows = []
    for (scenario, method, measure), values in draws.items():
        mean, error = mean_error(values)
        rows.append({"scenario": scenario, "method": method, "measure": measure, "draws": len(values), "mean": mean, "se": error, "median": float(np.median(values)) if values else None, "predicted": predicted.get((scenario, method, measure))})
    return {"coverage.tsv": table_text(("scenario", "method", "measure", "draws", "mean", "se", "median", "predicted"), rows)}


def write_predicted(out: Path) -> None:
    """The mean of each closed form over its draws, as the prediction for the method it stands for. The error ratio's is the median,
    because a draw that learns next to no variance has any ratio; so it has any slope, which is left out."""
    rows, measures = read_table(out / "fits.tsv", (*FITS, *MEASURES)), ("r2", *MEASURES)
    predictions = []
    for scenario, method in dict.fromkeys((row["scenario"], row["method"]) for row in rows if THEORY.get(row["method"], (None,) * 3)[2]):
        mine = [row for row in rows if (row["scenario"], row["method"]) == (scenario, method)]
        for measure in measures:
            if values := [float(row[measure]) for row in mine if row[measure]]:
                predictions.append({name: mine[0][name] for name in ("scenario", "heritability", "trained", "people", "scored")} | {"measure": measure, "what": THEORY[method][2], "predicted": f"{np.median(values) if measure == 'error_ratio' else np.mean(values):.3f}"})
    (out / "predicted.tsv").write_text(table_text(PREDICTED, predictions))
    print((out / "predicted.tsv").read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("fits", "predicted", "one"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--methods", nargs="+", default=[], metavar="METHOD=COMMIT")
    parser.add_argument("--settings", nargs="+", choices=list(SETTINGS), default=list(SETTINGS))
    parser.add_argument("--draws", type=int, nargs=2, default=(0, 100), metavar=("FIRST", "END"))
    parser.add_argument("--at-once", type=int, default=1, help="processes, each on its share of the cores")
    given = parser.parse_args()
    out, methods, settings = given.out.resolve(), dict(item.split("=") for item in given.methods), [SETTINGS[name] for name in given.settings]
    if given.step == "predicted":
        return write_predicted(out)
    if not methods:
        parser.error("name at least one method as METHOD=COMMIT")
    if given.step == "one":
        ((method, commit),) = methods.items()
        return one(out, settings[0], range(*given.draws), method, commit)
    fits(out, methods, settings, range(*given.draws), given.at_once)


if __name__ == "__main__":
    main()
