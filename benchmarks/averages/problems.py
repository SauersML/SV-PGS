"""One trait after the package's own fit, as a ``solvers.Problem`` with what its scores are judged by."""
from __future__ import annotations

import copy
import os
import pickle
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks import correctness
from benchmarks.averages.solvers import Problem


@contextmanager
def _watched(held: dict):
    """The package's one solution, its scoring model and the seconds of its average, kept as they pass, on a commit that searches orders or one that samples."""
    from sv_pgs import full_data_fit, stage2_wiring

    search, scoring, sample = full_data_fit._mode_mixture, stage2_wiring.scoring_models, getattr(full_data_fit, "sample_posterior", None)
    held["search"] = 0.0

    def searched(main, gaussian, statistics, prior, draw_count, working_bytes, seed, hyperparameters, *rest, **options):
        held["first"] = {"mean": main.mean[:, 0].copy(), "shift": main.shift[:, 0].copy(), "noise": float(main.noise[0]), "elbo": float(main.elbo[0]), "residual": np.array(main.residual[0])}
        began = time.perf_counter()
        result = search(main, gaussian, statistics, prior, draw_count, working_bytes, seed, hyperparameters, *rest, **options)
        held.update(main=main, prior=prior, hyperparameters=hyperparameters[0], mixture=result, search=held["search"] + time.perf_counter() - began)
        return result

    def sampled(*arguments, **options):
        began = time.perf_counter()
        result = sample(*arguments, **options)
        held["search"] += time.perf_counter() - began
        return result

    def scored(*arguments, **options):
        held["scoring"] = scoring(*arguments, **options)
        return held["scoring"]

    with patch.object(full_data_fit, "_mode_mixture", searched), patch.object(stage2_wiring, "scoring_models", scored), patch.object(full_data_fit, "sample_posterior", sampled, create=sample is None):
        yield


def problem_of(held: dict, codes: np.ndarray, covariates: np.ndarray, dtype=np.float64) -> tuple[Problem, dict]:
    """``codes``: every record's store codes in all people, the trained ones first; ``covariates`` of the trained ones, the intercept among them."""
    from sv_pgs.scale_mixture import class_log_density, log_scale

    main, prior, (scoring,) = held["main"], held["prior"], held["scoring"]
    rows, trained = np.asarray(scoring.store_rows), covariates.shape[0]
    root, noise = main.root[:, 0], held["first"]["noise"]
    basis = np.linalg.qr(root[:, None] * covariates)[0]
    columns = (codes[rows].astype(dtype) - scoring.signed_means[:, None].astype(dtype)) / scoring.signed_scales[:, None].astype(dtype)
    training = columns[:, :trained] * root[None, :].astype(dtype)
    training -= ((training @ basis) @ basis.T).astype(dtype)
    trait = main.projected_targets[0]
    problem = Problem(
        precision=training @ training.T / dtype(noise), score=(training @ trait).astype(np.float64) / noise, log_density=class_log_density(prior, held["hyperparameters"].coefficients),
        class_index=np.asarray(prior.class_index), log_scale=log_scale(prior, held["hyperparameters"].coefficients), nodes=np.asarray(prior.log_variance_grid),
        first=held["first"]["mean"],
    )
    size = np.diag(problem.precision)
    pulls = problem.score - problem.precision @ problem.first + size * problem.first
    # The residual is that of the package's means wherever its ascent stopped; its shifts are the products' only as far as the ascent has settled.
    checks = {
        "squares": float(np.abs(size * noise / main.member_squares[:, 0] - 1.0).max()),
        "residual": float(np.linalg.norm(trait - problem.first @ training - held["first"]["residual"]) / np.linalg.norm(trait)),
    }
    settled = float(np.abs(pulls - held["first"]["shift"]).max() / np.abs(held["first"]["shift"]).max())
    if max(checks.values()) > 1e-3:
        raise ValueError(f"not the package's problem: {checks}")
    return problem, {"scored": columns[:, trained:], "package": np.asarray(scoring.coefficients), "solutions": int(held["mixture"].counts[0]), "noise": noise, "rows": rows,
                     "search": held["search"], "shifts": settled, **checks}


def of_correctness(setting: correctness.Setting, seed: int) -> tuple[Problem, dict]:
    from sv_pgs.dosage_store import CODES_PER_DOSAGE

    draw, held = correctness.drawn(setting, seed), {}
    with _watched(held):
        row = correctness.by_the_package(draw, "full")
    if "scoring" not in held:
        raise ValueError(f"no score: {row}")
    problem, rest = problem_of(held, (draw.dosage * CODES_PER_DOSAGE).astype(np.uint8), draw.covariates[: correctness.TRAINED])
    centred = draw.dosage[:, correctness.TRAINED:] - draw.dosage[:, : correctness.TRAINED].mean(axis=1)[:, None]
    return problem, {**rest, "genetic": draw.effects @ centred, "svs": draw.is_sv[rest["rows"]], "genetic_svs": draw.effects[draw.is_sv] @ centred[draw.is_sv], "converged": bool(row["converged"]), "package_r2": row.get("r2"), "people inside": row.get("people_interval")}


def of_cohort(root: Path, name: str, people: int, arm: str = "full") -> tuple[Problem, dict]:
    """A trait of ``prior_study.traits`` on real haplotypes, fitted on ``people`` of the cohort's training people, with the prior
    learned (``full``) or the true one (``oracle``)."""
    from benchmarks.prior_study import arms

    cohort, held = arms.Cohort.open(root, "truth", people), {}
    with _watched(held):
        (result,) = arms.fit_arm(cohort, [root / "study" / name], arm)
    if "scoring" not in held or result["scores"] is None:
        raise ValueError(f"no score: {result['meta']}")
    codes = np.concatenate([np.asarray(cohort.codes)[:, cohort.training], np.asarray(cohort.codes)[:, cohort.test]], axis=1)
    problem, rest = problem_of(held, codes, cohort.covariates[cohort.training], np.float32)
    truth = np.load(root / "study" / name / "truth.npz")
    return problem, {**rest, "genetic": np.asarray(truth["genetic_value"])[cohort.test], "svs": cohort.table["is_sv"][rest["rows"]],
                     "genetic_svs": genetic_svs(cohort, truth), "converged": bool(result["meta"]["converged"]), "package_r2": None, "people inside": None, "seconds": result["meta"]["fit_seconds"]}


def genetic_svs(cohort, truth) -> np.ndarray:
    """What the SVs add to the held-out people's genetic value."""
    chosen = cohort.table["is_sv"][truth["causal"]]
    return truth["per_allele"][chosen] @ (cohort.dosages(truth["causal"][chosen], cohort.test) - truth["genotype_means"][chosen, None])


def _written(path: Path, write) -> None:
    """In one move, and only once: other workers may be writing the same file."""
    part = path.with_name(f"{path.name}.{os.getpid()}")
    with part.open("wb") as file:
        write(file)
    part.replace(path)


def saved(path: Path, make, *arguments) -> tuple[Problem, dict]:
    """The problem from ``path``, or made now and kept there. Measured traits of one cohort have the same products Xp'Xp and people, so a large
    problem's are kept once, beside it."""
    products, scored = path.with_name("products.npy"), path.with_name("scored.npy")
    if path.exists():
        problem, rest = pickle.loads(path.read_bytes())
        if problem.precision is None:
            problem.precision = np.load(products) / np.float32(rest["noise"])
            rest["scored"] = np.load(scored)
        return problem, rest
    problem, rest = made = make(*arguments)
    if problem.count < 2000:
        _written(path, lambda file: pickle.dump(made, file, protocol=5))
        return made
    if not products.exists():
        _written(products, lambda file: np.save(file, problem.precision * np.float32(rest["noise"])))
        _written(scored, lambda file: np.save(file, rest["scored"]))
    light = copy.copy(problem)
    light.precision = None
    _written(path, lambda file: pickle.dump((light, {name: value for name, value in rest.items() if name != "scored"}), file, protocol=5))
    return made
