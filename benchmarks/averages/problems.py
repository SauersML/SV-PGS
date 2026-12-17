"""One trait after the package's own fit, as a ``solvers.Problem`` with what its scores are judged by."""
from __future__ import annotations

import pickle
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks import correctness
from benchmarks.averages.solvers import Problem


def _watched(held: dict):
    """The package's search and its scoring model, kept as they pass."""
    from sv_pgs import full_data_fit, stage2_wiring

    search, scoring = full_data_fit._mode_mixture, stage2_wiring.scoring_models

    def searched(main, gaussian, statistics, prior, draw_count, working_bytes, seed, hyperparameters, *rest, **options):
        held["first"] = {"mean": main.mean[:, 0].copy(), "shift": main.shift[:, 0].copy(), "noise": float(main.noise[0]), "elbo": float(main.elbo[0])}
        result = search(main, gaussian, statistics, prior, draw_count, working_bytes, seed, hyperparameters, *rest, **options)
        held |= {"main": main, "prior": prior, "hyperparameters": hyperparameters[0], "mixture": result}
        return result

    def scored(*arguments, **options):
        held["scoring"] = scoring(*arguments, **options)
        return held["scoring"]

    return patch.object(full_data_fit, "_mode_mixture", searched), patch.object(stage2_wiring, "scoring_models", scored)


def problem_of(held: dict, codes: np.ndarray, covariates: np.ndarray, dtype=np.float64) -> tuple[Problem, dict]:
    """``codes``: every record's store codes in all people, the trained ones first; ``covariates`` of the trained ones, the intercept among them."""
    from sv_pgs.scale_mixture_ep import class_log_density, log_scale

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
    checks = {
        "squares": float(np.abs(size * noise / main.member_squares[:, 0] - 1.0).max()),
        "shifts": float(np.abs(pulls - held["first"]["shift"]).max() / np.abs(held["first"]["shift"]).max()),
    }
    if max(checks.values()) > 1e-2:
        raise ValueError(f"not the package's problem: {checks}")
    return problem, {"scored": columns[:, trained:], "package": np.asarray(held["mixture"].mean[:, 0]), "solutions": int(held["mixture"].counts[0]), "noise": noise, **checks}


def of_correctness(setting: correctness.Setting, seed: int) -> tuple[Problem, dict]:
    from sv_pgs.dosage_store import CODES_PER_DOSAGE

    draw, held = correctness.drawn(setting, seed), {}
    search, scoring = _watched(held)
    with search, scoring:
        row = correctness.by_the_package(draw, "full")
    if "scoring" not in held:
        raise ValueError(f"no score: {row}")
    problem, rest = problem_of(held, (draw.dosage * CODES_PER_DOSAGE).astype(np.uint8), draw.covariates[: correctness.TRAINED])
    centred = draw.dosage[:, correctness.TRAINED:] - draw.dosage[:, : correctness.TRAINED].mean(axis=1)[:, None]
    return problem, {**rest, "genetic": draw.effects @ centred, "converged": bool(row["converged"]), "package_r2": row.get("r2")}


def saved(path: Path, make, *arguments) -> tuple[Problem, dict]:
    """The problem from ``path``, or made now and kept there."""
    if path.exists():
        return pickle.loads(path.read_bytes())
    made = make(*arguments)
    part = path.with_suffix(".part")
    part.write_bytes(pickle.dumps(made, protocol=5))
    part.rename(path)
    return made
