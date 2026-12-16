"""The learned prior against simpler priors and the true one, in one engine, on ``prior_truth``'s traits.

Arms (all by ``stage2_wiring.fit_models``, the same genotypes, covariates, inference, mode mixture and scoring):

- ``full``: the production prior: a density per variant class, smooths of length, frequency and every annotation.
- ``one_density``: one learned density for all records; no class, frequency or annotation enters.
- ``one_gaussian``: one Gaussian for all records, its variance the maximum of the engine's own evidence (the ELBO).
- ``oracle``: the prior the effects were drawn from, given; nothing about it is learned.

The last two replace the empirical Bayes step from here, so that production code carries no option for a benchmark.
Outside methods run through ``harness.run`` on the same scenario folders.

    python -m benchmarks.bench_sim.prior_arms fit --cohort <cohort/chr22> --arm full --train 5000 --scenarios sparse --out <results>
    python -m benchmarks.bench_sim.prior_arms table --out <results>
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import resource
import shutil
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator

import numpy as np

from benchmarks.bench_sim import harness, prior_truth
from benchmarks.svpgs_method import _HarnessCodes, _restricted, write_store
from sv_pgs import full_data_fit, stage2_wiring
from sv_pgs.annotation_design import AnnotationDesign
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.config import TraitType, VariantClass
from sv_pgs.dosage_store import VARIANT_CLASSES, DosageStore
from sv_pgs.fast_scoring import ScoringPlan, score_genetic
from sv_pgs.fit_model import DRAW_COUNT
from sv_pgs.scale_mixture_ep import (
    HyperStep, MixtureHyperparameters, OuterFit, ScaleMixturePrior, prior_second_moment, scale_mixture_prior,
)

ARMS = ("full", "one_density", "one_gaussian", "oracle")
INTERVAL = 0.9
RECORD = "record"
"""The store column that carries each record's row to the oracle's prior."""
GAUSSIAN_SPACING = 0.1
"""``one_gaussian``'s lattice of log variances: a variance between two nodes is their mixture, within 0.3% of one
Gaussian's fourth moment."""
GOLDEN = 0.5 * (np.sqrt(5.0) - 1.0)


@contextlib.contextmanager
def replaced(module, **values) -> Iterator[None]:
    before = {name: getattr(module, name) for name in values}
    for name, value in values.items():
        setattr(module, name, value)
    try:
        yield
    finally:
        for name, value in before.items():
            setattr(module, name, value)


def density_hyperparameters(prior: ScaleMixturePrior, weights: np.ndarray) -> MixtureHyperparameters:
    """The hyperparameters whose class densities are ``weights`` [classes, nodes] on the prior's lattice."""
    log_weights = np.log(np.maximum(weights, 1e-200))
    basis = prior.coefficient_map[: prior.grid_size, : prior.pooled_size]
    parts = [basis.T @ log_weights[0]]
    if prior.class_count > 1:
        parts += [basis.T @ (row - log_weights[0]) for row in log_weights]
    coefficients = np.zeros(prior.coefficient_size)
    head = np.concatenate(parts)
    coefficients[: head.size] = head
    return MixtureHyperparameters(coefficients=coefficients, log_smoothing=np.zeros(len(prior.smoothing_blocks)))


def settled(hyperparameters: MixtureHyperparameters, tolerance: float) -> OuterFit:
    """The outer loop's record where there is nothing left to learn."""
    step = HyperStep(hyperparameters=hyperparameters, evidence=np.nan, smoothing_gradient=0.0, stationarity_steps=np.zeros(0),
                     stationarity_errors=np.zeros(0), stationarity_gain=0.0)
    return OuterFit(hyperparameters=hyperparameters, step=step, newton_decrement=0.0, remaining_gain=0.0, prediction_move=0.0,
                    prediction_tolerance=2.0 * tolerance, iterations=1, halvings=0, unresolved=0, history=(), certified=True)


def fixed_points(oracle, hyperparameters: list[MixtureHyperparameters]) -> np.ndarray:
    if any(point is None for point in oracle(hyperparameters)):
        raise FloatingPointError(f"no fixed point at given hyperparameters: {oracle.refusals}")
    return np.array(oracle.elbo, dtype=np.float64)


def given_prior(prior, starts, oracle, _working_bytes, tolerance) -> list[OuterFit]:
    fixed_points(oracle, list(starts))
    return [settled(start, tolerance) for start in starts]


def best_gaussian(prior, starts, oracle, working_bytes, tolerance) -> list[OuterFit]:
    """Each model's one Gaussian variance at the ELBO's maximum over the lattice, by golden sections, all models at once.
    A start that is a density already (the band fit's, continued on the samples) is kept."""
    if any(np.any(start.coefficients) for start in starts):
        return given_prior(prior, starts, oracle, working_bytes, tolerance)
    nodes = np.asarray(prior.log_variance_grid)

    def at(level: np.ndarray) -> list[MixtureHyperparameters]:
        result = []
        for value in level:
            lower = int(np.clip(np.searchsorted(nodes, value) - 1, 0, nodes.size - 2))
            upper_share = (np.exp(value) - np.exp(nodes[lower])) / (np.exp(nodes[lower + 1]) - np.exp(nodes[lower]))
            weights = np.zeros((1, nodes.size))
            weights[0, lower], weights[0, lower + 1] = 1.0 - upper_share, upper_share
            result.append(density_hyperparameters(prior, weights))
        return result

    low, high = np.full(len(starts), nodes[0]), np.full(len(starts), nodes[-1])
    inner, outer = high - GOLDEN * (high - low), low + GOLDEN * (high - low)
    inner_value, outer_value = fixed_points(oracle, at(inner)), fixed_points(oracle, at(outer))
    while np.max(high - low) > GAUSSIAN_SPACING:
        left = inner_value > outer_value
        low, high = np.where(left, low, inner), np.where(left, outer, high)
        inner, outer = high - GOLDEN * (high - low), low + GOLDEN * (high - low)
        fresh = fixed_points(oracle, at(np.where(left, inner, outer)))
        inner_value, outer_value = np.where(left, fresh, outer_value), np.where(left, inner_value, fresh)
    chosen = at(0.5 * (low + high))
    fixed_points(oracle, chosen)
    return [settled(entry, tolerance) for entry in chosen]


@contextlib.contextmanager
def arm_prior(arm: str, truth: dict | None, table: dict, models: int) -> Iterator[None]:
    """The engine with ``arm``'s prior in place of the production one."""
    if arm == "full":
        yield
        return
    if arm == "one_density":
        with replaced(stage2_wiring, frequency_annotation=lambda _values: {}):
            yield
        return
    members: dict[str, np.ndarray] = {}
    production_fit = stage2_wiring.fit_full_data

    def no_annotations(annotations, _legends, *, class_index, **_options) -> AnnotationDesign:
        members["rows"] = np.asarray(annotations[RECORD]).astype(np.int64)
        return AnnotationDesign(design=np.zeros((class_index.shape[0], 0)), groups=(), names=())

    def simple_prior(*, class_index, log_variance_offset, nodes, floor, top, **_design) -> ScaleMixturePrior:
        if arm == "one_gaussian":
            nodes = np.arange(nodes[0], nodes[-1], GAUSSIAN_SPACING)
        else:
            log_variance_offset = log_variance_offset + truth["log_scale"][members["rows"]]
            nodes, floor, top = truth["nodes"], truth["nodes"][0], truth["nodes"][-1]
            first = np.unique(class_index, return_index=True)[1]
            members["weights"] = truth["weights"][np.asarray(table["class_index"])[members["rows"][first]]]
        return scale_mixture_prior(
            class_index=class_index, log_variance_offset=log_variance_offset, annotation_design=np.zeros((class_index.shape[0], 0)),
            annotation_groups=(), nodes=nodes, floor=floor, top=top,
        )

    def fit_given(**arguments):
        prior = arguments["prior"]
        if arm == "oracle":
            start = density_hyperparameters(prior, members["weights"])
        else:
            start = MixtureHyperparameters(coefficients=np.zeros(prior.coefficient_size), log_smoothing=np.zeros(len(prior.smoothing_blocks)))
        return production_fit(**{"starts": [start] * models, **arguments, "warm_start": None})

    unmoved = SimpleNamespace(refine=False, extend=False, record=lambda: "the prior is given")
    with (
        replaced(stage2_wiring, annotation_design=no_annotations, scale_mixture_prior=simple_prior, fit_full_data=fit_given,
                 lattice_check=lambda *_arguments: unmoved),
        replaced(full_data_fit, _timed_hyperparameters=given_prior if arm == "oracle" else best_gaussian),
    ):
        yield


def scenario_folders(cohort: Path, scenarios: list[str], heritabilities: list[float], seeds: int) -> list[Path]:
    return [cohort / "study" / f"{scenario}_h{heritability}_s{seed}" for scenario in scenarios for heritability in heritabilities for seed in range(seeds)]


def fit_arm(cohort: Path, folders: list[Path], arm: str, train_count: int, train_seed: int) -> tuple[list[dict], object]:
    """``arm`` fitted on the scenarios ``folders`` (together where they share a prior), each with what it learned."""
    train, test = harness.views(cohort, folders[0], len(os.sched_getaffinity(0)), "truth", (), train_count, train_seed)
    table = {name: (values.tolist() if name == "class_labels" else values) for name, values in np.load(cohort / "study_table.npz").items()}
    phenotypes = np.column_stack([np.load(folder / "truth.npz")["phenotype"][train._columns] for folder in folders])
    trait_types = [
        TraitType.BINARY if json.loads((folder / "scenario.json").read_text())["params"]["binary"] else TraitType.QUANTITATIVE for folder in folders
    ]
    truth = dict(np.load(folders[0] / "truth.npz"))
    codes = {variant_class.value: index for index, variant_class in enumerate(VARIANT_CLASSES)}
    count = train.n_variants
    annotations = {"quality": np.ones(count), RECORD: np.arange(count, dtype=np.float64)}
    if arm == "full":
        annotations = {"quality": annotations["quality"], **{name: np.asarray(table[name], dtype=np.float64) for name in prior_truth.FIT_ANNOTATIONS}}
    elif arm == "one_density":
        annotations = {"quality": annotations["quality"]}
    classes = np.array([codes[name] for name in table["class_names"]], dtype=np.uint8)
    if arm in ("one_density", "one_gaussian"):
        classes[:] = codes[VariantClass.SNV.value]
    captured: list[tuple] = []
    production_scoring = stage2_wiring.scoring_models

    def capture(fit, prior, statistics, *arguments, **options):
        captured.append((fit.hyperparameters, prior))
        return production_scoring(fit, prior, statistics, *arguments, **options)

    work = Path(tempfile.mkdtemp(prefix="prior_arms_", dir=os.environ.get("TMPDIR")))
    try:
        started = time.time()
        store = write_store(
            work / "store", chromosome="chr22", position=train.variants["pos"], genetic_position_cm=train.variants["cm"],
            reference_length=train.variants["ref_len"], alternate_length=train.variants["alt_len"], variant_class=classes,
            annotations=annotations, annotation_legends={}, code_rows=lambda rows: np.ascontiguousarray(train.codes(np.arange(rows.start, rows.stop))),
            sample_count=train.n_samples,
        )
        stored = time.time() - started
        budget = detect_compute_budget()
        covariates = np.column_stack([np.ones(train.n_samples), train.covariates])
        started = time.time()
        with store, arm_prior(arm, truth, table, len(folders)), replaced(stage2_wiring, scoring_models=capture):
            (work / "fit").mkdir()
            fitted = stage2_wiring.fit_models(
                store=store, store_columns=np.arange(train.n_samples), covariates=covariates,
                covariate_columns=np.ones((len(folders), covariates.shape[1]), dtype=bool), targets=phenotypes,
                training=np.ones(phenotypes.shape, dtype=bool), trait_types=trait_types, log_variance_offset=None,
                budget=budget, work_dir=work / "fit", seed=prior_truth.STUDY_SEED, draw_count=DRAW_COUNT,
            )
        seconds = time.time() - started
    finally:
        shutil.rmtree(work, ignore_errors=True)
    certificate = fitted.certificate
    results = []
    for index, folder in enumerate(folders):
        # The prior each model was finished on; a fit that failed has none and is scored as no genetic effect.
        prior = next((prior for learned, prior in reversed(captured) if any(item is fitted.hyperparameters[index] for item in learned)), None)
        results.append({
            "folder": folder, "scoring": fitted.scoring[index],
            "prior_variance": None if prior is None else prior_second_moment(prior, fitted.hyperparameters[index]),
            "meta": {
                "arm": arm, "scenario": folder.name, "train_count": int(train.n_samples), "records": int(fitted.scoring[index].store_rows.size),
                "fit_seconds": seconds, "store_seconds": stored, "fitted_together": len(folders), "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                "cores": train.cores, "noise_variance": float(fitted.noise_variance[index]), "converged": bool(certificate.outer_criterion_met[index]),
                "outer_iterations": int(certificate.outer_iterations[index]), "remaining_gain": float(certificate.remaining_gain[index]),
                "effective_effects": float(certificate.effective_effects[index]), "mixture_components": int(certificate.mixture_components[index]),
                "passes": int(certificate.passes), "refusals": [reason for reason in certificate.refusals if reason.startswith(f"model {index}: ")],
            },
        })
    return results, test


def class_genetic_values(cohort: Path, folder: Path, columns: np.ndarray, table) -> np.ndarray:
    """The true genetic value of the people ``columns``: the total, then each class's part."""
    truth = np.load(folder / "truth.npz")
    causal = truth["causal"]
    genotypes = np.load(cohort / "truth_G.npy", mmap_mode="r")
    labels = table["class_labels"].tolist()
    parts = np.zeros((columns.size, 1 + len(labels)))
    classes = table["class_index"][causal]
    for first in range(0, causal.size, 1024):
        rows = slice(first, first + 1024)
        centred = np.asarray(genotypes[causal[rows]])[:, columns] - truth["genotype_means"][rows, None]
        for index in np.unique(classes[rows]):
            members = classes[rows] == index
            parts[:, 1 + index] += truth["per_allele"][rows][members] @ centred[members]
    parts[:, 0] = parts[:, 1:].sum(axis=1)
    return parts


def assess(cohort: Path, result: dict, test) -> dict:
    """One fit against the truth: accuracy and calibration in all test people, by ancestry and by class, and the prior
    it learned. ``r2`` and ``slope`` are against the simulated genetic value beyond the covariates
    (``harness.genetic_accuracy``); ``trait_r2`` and ``trait_slope`` against the trait."""
    table = np.load(cohort / "study_table.npz")
    labels = table["class_labels"].tolist()
    scoring, folder = result["scoring"], result["folder"]
    truth = np.load(folder / "truth.npz")
    if result["prior_variance"] is None:
        return {**result["meta"], "r2": 0.0, "slope": float("nan"), "coverage": float("nan"), "failed": True}
    row_class = table["class_index"][np.asarray(scoring.store_rows)]
    present = [index for index in range(len(labels)) if np.any(row_class == index)]
    models = [scoring, *(_restricted(scoring, row_class == index) for index in present)]
    scores = score_genetic(_HarnessCodes(test, np.arange(test.n_variants)), ScoringPlan.from_models(models), detect_compute_budget(), draws="keep")
    lower, upper = scores.credible_interval(INTERVAL)
    values = class_genetic_values(cohort, folder, test._columns, table)
    group = np.load(cohort / "samples.npz")
    people = group["group"][test._columns]
    outcome = truth["phenotype"][test._columns]
    record = dict(result["meta"])
    record["score_sd"] = float(scores.means[:, 0].std())
    if folder.name.startswith("null"):
        return {**record, "r2": 0.0, "slope": float("nan"), "coverage": float(np.mean((lower[:, 0] <= 0.0) & (upper[:, 0] >= 0.0))),
                "variance": {"true": 0.0, "learned": float(result["prior_variance"].sum())}}
    record["r2"], record["slope"] = harness.genetic_accuracy(values[:, 0], scores.means[:, 0], test.covariates)
    record["trait_r2"], record["trait_slope"] = harness.incremental_r2(outcome, scores.means[:, 0], test.covariates)
    if np.unique(outcome).size == 2:
        record["auc"] = harness.auc(outcome, scores.means[:, 0])
    record["coverage"] = float(np.mean((values[:, 0] >= lower[:, 0]) & (values[:, 0] <= upper[:, 0])))
    record["interval_width"] = float(np.mean(upper[:, 0] - lower[:, 0]))
    record["error_sd"] = float(np.std(values[:, 0] - scores.means[:, 0]))
    record["ancestry"] = {}
    for index, name in enumerate(group["group_names"]):
        members = people == index
        r2, slope = harness.genetic_accuracy(values[members, 0], scores.means[members, 0], test.covariates[members])
        inside = (values[members, 0] >= lower[members, 0]) & (values[members, 0] <= upper[members, 0])
        record["ancestry"][str(name)] = {"r2": r2, "slope": slope, "coverage": float(inside.mean())}
    genotype_variance = np.square(np.asarray(scoring.signed_scales) / harness.CODES_PER_DOSAGE)
    true_variance = genotype_variance * np.exp(truth["log_scale"])[np.asarray(scoring.store_rows)] * (truth["weights"] @ np.exp(truth["nodes"]))[row_class]
    effects = np.zeros(table["class_index"].size)
    effects[truth["causal"]] = truth["per_allele"]
    realized = genotype_variance * np.square(effects[np.asarray(scoring.store_rows)])
    learned = result["prior_variance"]
    record["variance"] = {"true": float(true_variance.sum()), "learned": float(learned.sum()), "realized": float(realized.sum())}
    record["class"] = {}
    for position, index in enumerate(present, start=1):
        members = row_class == index
        value, score = values[:, 1 + index], scores.means[:, position]
        r2, slope = harness.genetic_accuracy(value, score, test.covariates) if value.std() > 0.0 and score.std() > 0.0 else (0.0, float("nan"))
        log_true, log_learned = np.log(true_variance[members]), np.log(learned[members])
        record["class"][labels[index]] = {
            "records": int(members.sum()), "r2": r2, "slope": slope, "coverage": float(np.mean((value >= lower[:, position]) & (value <= upper[:, position]))),
            "true_variance": float(true_variance[members].sum()), "learned_variance": float(learned[members].sum()), "realized_variance": float(realized[members].sum()),
            # The learned curve against the true one: the log prior variance of the class's records.
            "curve_correlation": float(np.corrcoef(log_true, log_learned)[0, 1]) if members.sum() > 2 else None,
            "curve_error": float(np.std(log_true - log_learned)),
        }
    return record


def table(out: Path) -> None:
    """Per arm, scenario, heritability and number of people: the mean over seeds with its Monte Carlo error, and the
    paired difference from ``full``."""
    records = [json.loads(path.read_text()) for path in sorted(out.glob("*/*/result.json"))]
    cells: dict[tuple, dict[tuple, dict]] = {}
    for record in records:
        scenario, seed = record["scenario"].rsplit("_s", 1)
        cells.setdefault((scenario, record["train_count"]), {})[(record["arm"], int(seed))] = record
    print("scenario\tpeople\tarm\tseeds\tr2\tse\tfull_minus_arm\tse\tslope\tcoverage\tconverged")
    for (scenario, people), entries in sorted(cells.items()):
        for arm in dict.fromkeys(name for name, _seed in sorted(entries)):
            seeds = [seed for name, seed in entries if name == arm]
            values = np.array([entries[arm, seed]["r2"] for seed in seeds])
            paired = np.array([entries["full", seed]["r2"] - entries[arm, seed]["r2"] for seed in seeds if ("full", seed) in entries])

            def error(sample: np.ndarray) -> float:
                return float(sample.std(ddof=1) / np.sqrt(sample.size)) if sample.size > 1 else float("nan")

            mean = [float(np.mean([entries[arm, seed].get(name, np.nan) for seed in seeds])) for name in ("slope", "coverage", "converged")]
            print(f"{scenario}\t{people}\t{arm}\t{len(seeds)}\t{values.mean():.4f}\t{error(values):.4f}\t"
                  f"{paired.mean() if paired.size else float('nan'):.4f}\t{error(paired):.4f}\t{mean[0]:.3f}\t{mean[1]:.3f}\t{mean[2]:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("--cohort", type=Path, required=True)
    fit.add_argument("--arm", choices=ARMS, required=True)
    fit.add_argument("--train", type=int, required=True)
    fit.add_argument("--train-seed", type=int, default=0)
    fit.add_argument("--scenarios", nargs="+", choices=prior_truth.SCENARIOS, required=True)
    fit.add_argument("--heritabilities", nargs="+", type=float, default=list(prior_truth.HERITABILITIES))
    fit.add_argument("--seeds", type=int, default=5)
    fit.add_argument("--out", type=Path, required=True)
    commands.add_parser("table").add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "table":
        table(args.out)
        return
    # The oracle's prior is one scenario's at one heritability; a binary trait is a group of its own in any arm.
    together = [(args.scenarios, args.heritabilities)] if args.arm != "oracle" else [([name], [value]) for name in args.scenarios for value in args.heritabilities]
    for scenarios, heritabilities in together:
        folders = scenario_folders(args.cohort, scenarios, heritabilities, args.seeds)
        results, test = fit_arm(args.cohort, folders, args.arm, args.train, args.train_seed)
        for result in results:
            record = assess(args.cohort, result, test)
            out = args.out / f"{args.arm}_n{args.train}" / result["folder"].name
            out.mkdir(parents=True, exist_ok=True)
            (out / "result.json").write_text(json.dumps(record, indent=1))
            print(json.dumps({name: record[name] for name in ("arm", "scenario", "train_count", "r2", "slope", "coverage", "converged", "score_sd", "fit_seconds", "peak_rss_gb") if name in record}), flush=True)


if __name__ == "__main__":
    main()
