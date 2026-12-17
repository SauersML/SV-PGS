"""Small, strange data sets by the thousand: does every fit end, and is its score never clearly worse than ridge regression's?

    uv run python -m benchmarks.failures --seeds 0 400 --out fits.tsv

A data set is a function of its seed: 20 to 500 people in training and 500 more to score, 1 to 3,000 records in linkage
disequilibrium, one to three traits, and up to two of the oddities in ``ODDITIES``. Each is fitted by the package in a process
of its own that can be killed, so a crash, a hang and a dead process are results like any other. One row per trait:

- ``outcome``: ``score``; ``ridge``, the package gave ridge regression because the trait's fit found nothing to return
  (``full_data_fit.ridge_fit``); ``failed``, not even that; ``refused``, one sentence before the work starts; ``crash``, an exception that ended the call and with it every trait; ``limit``, over the
  seconds allowed; ``died``, the process ended by itself.
- ``r2``: of the score with the true genetic value in the 500, and ``ridge_r2`` that of ridge regression with its variance by
  restricted likelihood, worked out here from the same data; ``moment_r2`` with the moment estimate instead, as the
  package's ridge has it. ``collapse`` is ``yes`` where the first is lower by more than
  ``CLEARLY`` and by more than a fifth.
- ``left_out``: what a fit can know about itself without the truth, for quantitative traits. Half the training people times the log
  of ridge's generalized cross-validation over the fit's, n |y - f|^2 / (n - tr df/dy)^2: positive where the fit predicts a person
  it hasn't seen better than ridge does. A fit's f has df/dy = X R^-1 X' / s with R = diag(1 / v - omega) + X'X / s, v the
  posterior variances (``full_data_fit``), and what its modes' weights add (``divergence``).
- ``sweeps``: the passes over the records in the fit's solves; ``plans``: how often the search planned its prior; ``most_values``,
  ``most_passes``, ``most_lines``: the most evaluations of the evidence, of the objective and of its line integrals that one plan
  took. They say where a loop needs a bound.
- ``fallback``, ``fallback_r2``: outcome and r2 of a second fit whose search finds nothing, on purpose. It should always be
  ``ridge``, as good as ``ridge_r2`` where the trait is quantitative.
- ``again``: every ``STOPPED``th data set that was fitted is fitted once more, killed at a random moment, and started again with
  what that run left behind. ``same`` where outcome and r2 are then those of the undisturbed fit, else the outcome it had.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import multiprocessing
import os
import re
import sys
import tempfile
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field
from multiprocessing.connection import wait
from pathlib import Path
from unittest import mock

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import norm

SCORED = 500
CLEARLY = 0.02
STOPPED = 10
COUNTED = {"most_values": ("_evidence_once",), "most_passes": ("_data_objective", "_data_value"), "most_lines": ("_line_log_integrals",)}
COLUMNS = ("seed", "trait", "oddities", "people", "records", "kind", "cases", "heritability", "causal", "outcome", "converged", "collapse", "r2", "ridge_r2", "moment_r2",
           "left_out", "modes", "seconds", "sweeps", "plans", *COUNTED, "fallback", "fallback_r2", "again", "commit", "note")


@dataclass
class Data:
    """One data set: dosages [people, records] in thousandths of an allele, the first ``people`` rows in training."""

    rng: np.random.Generator
    people: int
    dosage: np.ndarray
    covariates: np.ndarray
    genetic: np.ndarray
    targets: np.ndarray
    kinds: list[str]
    training: np.ndarray
    heritability: float
    causal: int
    memory: int = 1 << 31
    oddities: list[str] = field(default_factory=list)


def linked_dosages(rng: np.random.Generator, people: int, records: int) -> np.ndarray:
    """Two haplotypes a person, neighbouring records correlated, frequencies from .005 to .5."""
    closeness, frequency = rng.choice([0.0, 0.7, 0.95, 0.995]), np.exp(rng.uniform(np.log(0.005), np.log(0.5), records))
    values = rng.normal(size=(2 * people, records))
    for record in range(1, records):
        values[:, record] = closeness * values[:, record - 1] + np.sqrt(1 - closeness**2) * values[:, record]
    alleles = values < norm.ppf(frequency)
    return 1000 * (alleles[:people].astype(np.int64) + alleles[people:])


def trait(data: Data, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """(genetic value, outcome) of one more trait on ``data``'s dosages and first covariate."""
    rng, spread = data.rng, data.dosage.std(axis=0)
    effects = np.zeros(spread.size)
    chosen = rng.choice(spread.size, size=min(data.causal, spread.size), replace=False)
    effects[chosen] = rng.normal(size=chosen.size) / np.maximum(spread[chosen], 1.0)
    genetic = (data.dosage - data.dosage.mean(axis=0)) @ effects
    genetic *= np.sqrt(data.heritability) / max(genetic.std(), 1e-300)
    value = genetic + 0.3 * (data.covariates[:, 0] if data.covariates.size else 0.0) + np.sqrt(1 - data.heritability) * rng.normal(size=genetic.size)
    if kind == "binary":
        value = with_cases(data, value, int(rng.choice([5, 10, 25, 50, data.people // 2])))
    return genetic, value


def with_cases(data: Data, liability: np.ndarray, cases: int) -> np.ndarray:
    """The outcome with this many cases in training, the people of the highest liability."""
    ranked = np.sort(liability[: data.people])[::-1]
    count = min(max(cases, 0), data.people)
    level = np.inf if count == 0 else -np.inf if count == data.people else ranked[count - 1]
    return (liability >= level).astype(float)


def _cases(count: int):
    def change(data: Data) -> None:
        data.kinds[0], (data.genetic[:, 0], liability) = "binary", trait(data, "quantitative")
        data.targets[:, 0] = with_cases(data, liability, count if count >= 0 else data.people + count)
    return change


def _covariates(columns):
    def change(data: Data) -> None:
        data.covariates = np.column_stack([data.covariates, columns(data)])
    return change


def _outcome(value):
    def change(data: Data) -> None:
        data.kinds[0], (data.genetic[:, 0], outcome) = "quantitative", trait(data, "quantitative")
        data.targets[:, 0] = value(data, outcome)
    return change


def _records(columns):
    """Replace the dosages of a third of the records, before any trait is drawn from them."""
    def change(data: Data) -> None:
        third = data.rng.choice(data.dosage.shape[1], size=max(1, data.dosage.shape[1] // 3), replace=False)
        data.dosage[:, third] = columns(data, third)
    return change


def _one_carrier(data: Data, third: np.ndarray) -> np.ndarray:
    values = np.zeros((data.dosage.shape[0], third.size), dtype=np.int64)
    values[data.rng.integers(data.people, size=third.size), np.arange(third.size)] = 1000
    return values


def _near_copies(data: Data, third: np.ndarray) -> np.ndarray:
    values = np.repeat(data.dosage[:, third[:1]], third.size, axis=1)
    moved = data.rng.random(values.shape) < 1.0 / data.people
    return np.where(moved, 1000, values)


def _more_traits(data: Data) -> None:
    """Two more traits beside the first, one of them for half of the people."""
    for kind in ("quantitative", "binary"):
        genetic, value = trait(data, kind)
        data.genetic, data.targets = np.column_stack([data.genetic, genetic]), np.column_stack([data.targets, value])
        data.training = np.column_stack([data.training, data.training[:, 0]])
        data.kinds.append(kind)
    data.training[: data.people // 2, 1] = False


def _little_memory(data: Data) -> None:
    data.memory = 1 << 27


# What is done to the records comes before the traits are drawn, everything else after.
ON_RECORDS = {
    "records without variation": _records(lambda data, third: np.full((data.dosage.shape[0], third.size), 2000)),
    "exact copies": _records(lambda data, third: np.repeat(data.dosage[:, third[:1]], third.size, axis=1)),
    "near copies": _records(_near_copies),
    "mirrored copies": _records(lambda data, third: np.repeat(2000 - data.dosage[:, third[:1]], third.size, axis=1)),
    "one carrier": _records(_one_carrier),
    "no record varies": lambda data: data.dosage.fill(1000),
    "one record": lambda data: setattr(data, "dosage", data.dosage[:, :1]),
    "many records": lambda data: setattr(data, "dosage", linked_dosages(data.rng, data.dosage.shape[0], 12_000)),
}
ODDITIES = ON_RECORDS | {
    "no case": _cases(0), "one case": _cases(1), "two cases": _cases(2), "five cases": _cases(5), "all but three cases": _cases(-3), "all cases": _cases(10**9),
    "constant covariate": _covariates(lambda data: np.full(data.targets.shape[0], 7.0)),
    "repeated covariate": _covariates(lambda data: data.covariates[:, [0, 0]] * [1.0, -3.0]),
    "nearly repeated covariate": _covariates(lambda data: data.covariates[:, 0] + 1e-7 * data.rng.normal(size=data.targets.shape[0])),
    "covariates for half the people": _covariates(lambda data: data.rng.normal(size=(data.targets.shape[0], data.people // 2))),
    "one person more than covariates": _covariates(lambda data: data.rng.normal(size=(data.targets.shape[0], data.people - 3))),
    "more covariates than people": _covariates(lambda data: data.rng.normal(size=(data.targets.shape[0], data.people + 3))),
    "the outcome as a covariate": _covariates(lambda data: data.targets[:, 0]),
    "covariate in units of 1e-9": _covariates(lambda data: 1e9 * data.rng.normal(size=data.targets.shape[0])),
    "covariate in units of 1e9": _covariates(lambda data: 1e-9 * data.rng.normal(size=data.targets.shape[0])),
    "outcome in units of 1e-9": _outcome(lambda data, value: 1e9 * value), "outcome in units of 1e9": _outcome(lambda data, value: 1e-9 * value),
    "outcome far from zero": _outcome(lambda data, value: 1e6 + value),
    "constant outcome": _outcome(lambda data, value: np.full(value.size, 3.0)),
    "nearly constant outcome": _outcome(lambda data, value: np.where(value > np.quantile(value, 0.97), value, 0.0)),
    "heavy tails": _outcome(lambda data, value: np.sinh(2.0 * value)),
    "one outlier": _outcome(lambda data, value: np.where(np.arange(value.size) == 3, 1e5, value)),
    "whole numbers": _outcome(lambda data, value: np.rint(value)),
    "three traits": _more_traits, "little memory": _little_memory,
}


def data_set(seed: int) -> Data:
    rng = np.random.default_rng([20_261_216, seed])
    people, records = int(np.exp(rng.uniform(np.log(20), np.log(500)))), int(np.exp(rng.uniform(np.log(5), np.log(3_000))))
    data = Data(
        rng=rng, people=people, dosage=linked_dosages(rng, people + SCORED, records), covariates=rng.normal(size=(people + SCORED, 1)), genetic=np.empty(0),
        targets=np.empty(0), kinds=[str(rng.choice(["quantitative", "binary"]))], training=(np.arange(people + SCORED) < people)[:, None],
        heritability=float(rng.choice([0.0, 0.05, 0.2, 0.5, 0.9])), causal=int(rng.choice([1, 5, 50, 10**6])),
    )
    data.oddities = [str(name) for name in rng.choice(list(ODDITIES), size=rng.choice([0, 1, 2], p=[0.1, 0.6, 0.3]), replace=False)]
    for name in data.oddities:
        if name in ON_RECORDS:
            ODDITIES[name](data)
    genetic, value = trait(data, data.kinds[0])
    data.genetic, data.targets = genetic[:, None], value[:, None]
    for name in data.oddities:
        if name not in ON_RECORDS:
            ODDITIES[name](data)
    return data


def free(rows: int, covariates: np.ndarray) -> np.ndarray:
    """An orthonormal basis of the covariates and the intercept on the training people."""
    design = np.column_stack([np.ones(rows), covariates])
    left, singular, _ = np.linalg.svd(design / np.maximum(np.linalg.norm(design, axis=0), 1e-300), full_matrices=False)
    return left[:, singular > 1e-10 * singular[0]]


def cross_validation(residual: np.ndarray, divergence: float) -> float:
    """The generalized cross-validation of a fit with this ``residual`` and this trace of df/dy."""
    return residual.size * float(residual @ residual) / (residual.size - divergence) ** 2


def divergence(scoring, noise: float, codes: np.ndarray, basis: np.ndarray) -> float:
    """tr df/dy of a quantitative fit on its training people, whose ``codes`` [people, records] these are: each mode's own by its
    weight, and the modes' variance about their mean over the noise."""
    law = scoring.posterior_draws
    columns = codes / scoring.signed_scales
    columns -= basis @ (basis.T @ columns)
    prior = np.exp(-law.log_variance_grid[None, :] - law.log_scale[:, None])
    total, fitted = 0.0, []
    for shift, omega, weight in zip(law.shift, law.omega, law.weights):
        spread = 1.0 / (omega[:, None] + prior)
        chance = law.log_density[law.class_index] + 0.5 * np.log(spread * prior) + 0.5 * shift[:, None] ** 2 * spread
        chance = np.exp(chance - chance.max(axis=1, keepdims=True))
        chance /= chance.sum(axis=1, keepdims=True)
        mean = shift * np.sum(chance * spread, axis=1)
        variance = np.sum(chance * (spread + (shift[:, None] * spread) ** 2), axis=1) - mean**2
        system = np.eye(codes.shape[0]) + (columns * (variance / (1.0 - omega * variance))) @ columns.T / noise
        total += weight * (codes.shape[0] - np.trace(np.linalg.inv(system)) + basis.shape[1])
        fitted.append(columns @ mean)
    about = np.array(fitted) - law.weights @ np.array(fitted)
    return total + float(law.weights @ np.sum(about**2, axis=1)) / noise


def ridge(data: Data, index: int) -> tuple[np.ndarray, float, np.ndarray]:
    """(score of the people scored, generalized cross-validation) of ridge regression on standardized dosages, the share of the
    genetic variance where the restricted likelihood is highest, and the score with the moment estimate's share."""
    from sv_pgs.scale_mixture_ep import moment_start

    rows = np.flatnonzero(data.training[:, index])
    scored = np.arange(data.people, data.people + SCORED)
    spread = data.dosage[rows].std(axis=0)
    varying = spread > 0
    standard = (data.dosage[:, varying] - data.dosage[rows][:, varying].mean(axis=0)) / spread[varying] / np.sqrt(max(varying.sum(), 1))
    basis = free(rows.size, data.covariates[rows])
    outcome = data.targets[rows, index]
    residual = outcome - basis @ (basis.T @ outcome)
    freedom = rows.size - basis.shape[1]
    if freedom <= 1 or residual @ residual <= 1e-20 * (outcome @ outcome) or not varying.any():
        return np.zeros(SCORED), np.nan, np.zeros(SCORED)
    train = standard[rows] - basis @ (basis.T @ standard[rows])
    values, vectors = np.linalg.eigh(train @ train.T)
    values, turned = np.maximum(values, 0.0), vectors.T @ residual

    def misfit(share: float) -> float:
        total = share * values + 1.0 - share
        return freedom * np.log(np.sum(turned**2 / total)) + np.sum(np.log(total)) - (rows.size - freedom) * np.log(1.0 - share)

    grid = np.linspace(1e-4, 0.999, 60)
    lowest = int(np.argmin([misfit(share) for share in grid]))
    share = float(minimize_scalar(misfit, bounds=(grid[max(lowest - 1, 0)], grid[min(lowest + 1, 59)]), method="bounded").x)
    size, square = float(values.sum()), float(values @ values)
    moment = moment_start(
        target_square=float(turned @ turned), residual_dimension=float(freedom), score_square=float(values @ turned**2), gram_trace=size,
        weighted_diagonal=size, weighted_square=square, gram_square=square,
    )

    def effects_at(share: float) -> np.ndarray:
        return share * train.T @ (vectors @ (turned / (share * values + 1.0 - share)))

    total, effects = share * values + 1.0 - share, effects_at(share)
    return (
        standard[scored] @ effects, cross_validation(residual - train @ effects, float(np.sum(share * values / total)) + basis.shape[1]),
        standard[scored] @ effects_at(moment.mean_variance / (moment.mean_variance + moment.noise)),
    )


def squared_correlation(score: np.ndarray, truth: np.ndarray) -> float:
    return float(np.corrcoef(score, truth)[0, 1] ** 2) if np.ptp(score) > 0 and np.ptp(truth) > 0 else 0.0


def fitted_rows(data: Data, model, store, budget) -> list[dict[str, object]]:
    """What ``model`` gives for each trait, beside ridge regression."""
    from sv_pgs.artifact import _scores, model_subset
    from sv_pgs.model_acceptance import acceptance, unscorable_codes

    rows: list[dict[str, object]] = []
    scored = np.arange(data.people, data.people + SCORED)
    for index, trait_name in enumerate(model.model_names):
        own = model_subset(model, [trait_name])
        reference, ridge_error, by_moments = ridge(data, index)
        row: dict[str, object] = {"ridge_r2": squared_correlation(reference, data.genetic[scored, index]),
                                  "moment_r2": squared_correlation(by_moments, data.genetic[scored, index]), "converged": "yes" if own.converged[0] else "no"}
        failed = bool(unscorable_codes(acceptance(own.certificate, own.refusals)))
        # Ridge's prior has no coefficients.
        without_search = own.scoring[0].store_rows.size > 0 and own.hyperparameters[0].coefficients.size == 0
        row |= {"outcome": "failed" if failed else "ridge" if without_search else "score", "note": " | ".join(own.refusals)[:300]}
        training, scoring = np.flatnonzero(data.training[:, index]), own.scoring[0]
        people = np.concatenate([training, scored])
        genetic, linear = _scores([own], store, people, data.covariates[people], budget, None)
        row |= {"r2": squared_correlation(genetic.means[training.size:, 0], data.genetic[scored, index]), "modes": scoring.posterior_draws.weights.size}
        if data.kinds[index] == "quantitative" and np.isfinite(ridge_error) and not failed:
            codes = np.asarray(store.read_codes(0, store.n_variants), dtype=np.float64)[scoring.store_rows][:, training].T
            spent = divergence(scoring, float(own.noise_variance[0]), codes, free(training.size, data.covariates[training]))
            row["left_out"] = 0.5 * training.size * np.log(ridge_error / cross_validation(data.targets[training, index] - linear[: training.size, 0], spent))
        row["collapse"] = "yes" if row["ridge_r2"] - row["r2"] > max(CLEARLY, 0.2 * row["ridge_r2"]) else "no"
        rows.append(row)
    return rows


def counted() -> list[dict[str, int]]:
    """How often each plan of the prior's search from now on calls the functions of ``COUNTED``, one record a plan."""
    from sv_pgs import scale_mixture_ep

    plans: list[dict[str, int]] = []

    def counting(function, column):
        def call(*arguments, **options):
            if plans:
                plans[-1][column] += 1
            return function(*arguments, **options)

        return call

    for column, names in COUNTED.items():
        for name in names:
            setattr(scale_mixture_ep, name, counting(getattr(scale_mixture_ep, name), column))
    plan = scale_mixture_ep.hyper_step

    def planned(*arguments, **options):
        plans.append(dict.fromkeys(COUNTED, 0))
        return plan(*arguments, **options)

    scale_mixture_ep.hyper_step = planned
    return plans


def fit(seed: int, folder: Path, kind: str, plans: list[dict[str, int]]) -> list[dict[str, object]]:
    """The rows of one data set, whose store is in ``folder`` from its first fit on. ``kind`` is its ``Task``'s and ``plans``
    ``counted``'s list."""
    from sv_pgs import stage2_wiring
    from sv_pgs.dosage_store import DosageStore
    from tests.budgets import cpu_budget
    from tests.stores import write_store

    data = data_set(seed)
    if not (folder / "store").exists():
        write_store(folder / "store", [{"chr22": data.dosage.T}])
    store, budget = DosageStore.open(folder / "store"), cpu_budget(data.memory, 1)
    plans.clear()
    rows = attempt(data, store, budget, folder / ("plain" if kind == "plain" else "stopped"))
    counts = {"plans": len(plans), **{column: max((plan[column] for plan in plans), default=0) for column in COUNTED}}
    if kind == "plain":
        with mock.patch.object(stage2_wiring, "fit_empirical_bayes", side_effect=FloatingPointError("this search finds nothing, on purpose")):
            for row, other in zip(rows, attempt(data, store, budget, folder / "ridge")):
                row |= {"fallback": other["outcome"], "fallback_r2": other.get("r2", "")}
    return [described(data, seed, index) | row | counts for index, row in enumerate(rows)]


def attempt(data: Data, store, budget, work_dir: Path) -> list[dict[str, object]]:
    """What the package makes of each trait of ``data``: ``fitted_rows``, or the error that ended the call."""
    from sv_pgs import fit_model
    from sv_pgs.config import TraitType
    from sv_pgs.data import InputError

    work_dir.mkdir(exist_ok=True)
    everyone, traits, width = np.arange(data.targets.shape[0]), len(data.kinds), data.covariates.shape[1]
    started, seconds = time.perf_counter(), None
    try:
        model = fit_model.fit(fit_model.FitRequest(
            store=store, store_columns=everyone, covariates=data.covariates, covariate_names=tuple(f"c{index}" for index in range(width)),
            covariate_columns=np.ones((traits, width), dtype=bool), targets=np.where(data.training, data.targets, np.nan), training=data.training,
            model_names=tuple(f"trait{index}" for index in range(traits)), trait_types=tuple(TraitType(kind) for kind in data.kinds),
            research_ids=tuple(f"p{person}" for person in everyone), log_variance_offset=None, budget=budget, work_dir=work_dir, seed=3,
        ))
        seconds = time.perf_counter() - started
        rows = fitted_rows(data, model, store, budget)
    except Exception as error:  # a crash is what this script looks for
        frames = [frame for frame in traceback.extract_tb(error.__traceback__) if "sv_pgs" in frame.filename]
        place = f"{Path(frames[-1].filename).name}:{frames[-1].lineno} {frames[-1].name}: " if frames else ""
        note = f"{place}{type(error).__name__}: {' '.join(str(error).split())}"[:300]
        rows = [{"outcome": "refused" if isinstance(error, InputError) else "crash", "note": note} for _kind in data.kinds]
    return [row | {"seconds": time.perf_counter() - started if seconds is None else seconds} for row in rows]


def described(data: Data, seed: int, index: int) -> dict[str, object]:
    rows = data.training[:, index]
    return {
        "seed": seed, "trait": index, "oddities": " + ".join(data.oddities), "people": int(rows.sum()), "records": data.dosage.shape[1], "kind": data.kinds[index],
        "cases": int(data.targets[rows, index].sum()) if data.kinds[index] == "binary" else "", "heritability": data.heritability, "causal": min(data.causal, data.dosage.shape[1]),
    }


def work(connection, logs: Path) -> None:
    """A process that fits the data sets it is sent, each with its log in a file, so that the log outlives it."""
    plans = counted()
    while (task := connection.recv()) is not None:
        seed, folder, kind, name = task
        with (logs / name).open("w", buffering=1) as handle, contextlib.redirect_stderr(handle), contextlib.redirect_stdout(io.StringIO()):
            rows = fit(seed, folder, kind, plans)
        connection.send(rows)


@dataclass
class Task:
    """A fit to run: ``plain``, or of a data set already fitted (``rows``, in ``seconds``) the one to ``stop`` after ``allowed``
    seconds, or the one that starts ``again`` where that ended."""

    seed: int
    folder: tempfile.TemporaryDirectory
    allowed: float
    kind: str = "plain"
    rows: list[dict[str, object]] = field(default_factory=list)

    def message(self) -> tuple[int, Path, str, str]:
        return self.seed, Path(self.folder.name), self.kind, self.log

    @property
    def log(self) -> str:
        return f"{self.seed}.log" if self.kind == "plain" else f"{self.seed}-{self.kind}.log"


def run(seeds: list[int], workers: int, limit: float, logs: Path, scratch: Path):
    """Each data set's rows as they come. A process over its seconds is killed, and one that died is replaced."""
    context = multiprocessing.get_context("spawn")
    waiting = [Task(seed, tempfile.TemporaryDirectory(dir=scratch, ignore_cleanup_errors=True), limit) for seed in reversed(seeds)]
    running: dict = {}

    def start(process=None, connection=None) -> None:
        if process is None:
            connection, other = context.Pipe()
            process = context.Process(target=work, args=(other, logs))
            process.start()
            other.close()
        task = waiting.pop()
        connection.send(task.message())
        running[connection] = process, task, time.perf_counter()

    def without_a_word(task: Task, seconds: float, outcome: str, note: str) -> list[dict[str, object]]:
        data = data_set(task.seed)
        return [described(data, task.seed, index) | {"outcome": outcome, "seconds": seconds, "note": note[:300]} for index in range(len(data.kinds))]

    idle: list = []
    while waiting or running:
        while waiting and len(running) < workers:
            start(*(idle.pop() if idle else ()))
        ready = wait(list(running), timeout=0.1)
        for connection in list(running):
            process, task, started = running[connection]
            seconds = time.perf_counter() - started
            if connection in ready:
                try:
                    rows = connection.recv()
                    idle.append((process, connection))
                except EOFError:
                    process.join()
                    rows = without_a_word(task, seconds, "died", f"exit {process.exitcode}")
            elif seconds > task.allowed:
                process.kill()
                process.join()
                log = logs / task.log
                rows = without_a_word(task, seconds, "limit", (log.read_text().splitlines()[-1:] or [""])[0] if log.exists() else "")
            else:
                continue
            del running[connection]
            if task.kind == "stop":
                waiting.append(Task(task.seed, task.folder, limit, "again", task.rows))
                continue
            if task.kind == "again":
                for row, repeated in zip(task.rows, rows):
                    row["again"] = "same" if all(row.get(column) == repeated.get(column) for column in ("outcome", "r2")) else repeated["outcome"]
            elif task.seed % STOPPED == 0 and all(row["outcome"] in ("score", "ridge") for row in rows):
                share = np.random.default_rng([task.seed, STOPPED]).uniform()
                waiting.append(Task(task.seed, task.folder, share * float(rows[0]["seconds"]), "stop", rows))
                continue
            task.folder.cleanup()
            yield task.seed, task.rows or rows
    for process, connection in idle:
        connection.send(None)
        process.join()


def main() -> None:
    from benchmarks.compare_commits import git

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs=2, required=True, metavar=("FIRST", "END"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=float, default=120.0, help="seconds after which a data set's fit is killed")
    parser.add_argument("--minutes", type=float, default=np.inf, help="no data set is started after this many minutes")
    parser.add_argument("--logs", type=Path, help="keep each data set's log here")
    arguments = parser.parse_args()
    commit, counts, started = git("rev-parse", "HEAD")[:8], Counter(), time.perf_counter()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch, arguments.out.open("w") as table:
        logs = arguments.logs or Path(scratch)
        logs.mkdir(parents=True, exist_ok=True)
        table.write("\t".join(COLUMNS) + "\n")
        seeds = list(range(*arguments.seeds))
        while seeds and time.perf_counter() - started < 60 * arguments.minutes:
            batch, seeds = seeds[: 4 * arguments.workers], seeds[4 * arguments.workers:]
            for seed, rows in run(batch, arguments.workers, arguments.limit, logs, Path(scratch)):
                log = logs / f"{seed}.log"
                sweeps = sum(int(count) for count in re.findall(r"mean-field solve: .* after (\d+) sweeps", log.read_text() if log.exists() else ""))
                for row in rows:
                    row |= {"commit": commit, "sweeps": sweeps}
                    line = "\t".join(f"{value:.4g}" if isinstance(value := row.get(column, ""), float) else str(value).replace("\t", " ") for column in COLUMNS)
                    table.write(line + "\n")
                    counts["traits"] += 1
                    counts[str(row["outcome"])] += 1
                    counts["collapse"] += row.get("collapse") == "yes"
                    counts["not converged"] += row.get("converged") == "no"
                    changed = row.get("again", "same") != "same"
                    counts["another fit after a stop"] += changed
                    unsaved = row["outcome"] in ("score", "ridge") and row.get("fallback") != "ridge"
                    counts["no ridge to fall back on"] += unsaved
                    if row["outcome"] not in ("score", "refused") or row.get("collapse") == "yes" or changed or unsaved:
                        print(line, flush=True)
                table.flush()
    print(dict(counts), flush=True)
    if not counts["traits"]:
        sys.exit("no data set was fitted")


if __name__ == "__main__":
    main()
