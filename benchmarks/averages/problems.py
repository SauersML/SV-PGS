"""One trait after the package's own fit, as a ``solvers.Problem`` with what its scores are judged by."""
from __future__ import annotations

import copy
import os
import pickle
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks import correctness
from benchmarks.averages.solvers import Problem


@contextmanager
def _watched(held: dict):
    """What of a fit is judged here, kept as it passes: its scoring model, a searched prior's main solution and average, or a learned trait's starts, verdict and chains. Also on a commit
    before measured traits were learned."""
    from sv_pgs import full_data_fit, stage2_wiring

    held["search"] = 0.0

    def kept(module, name: str, note, begun=lambda _given: None):
        """``module``'s function ``name``, with what it was given and gave noted, and its seconds; ``begun`` sees what it is given before it changes any of it."""
        real = getattr(module, name)

        def called(*arguments, **options):
            begun(arguments)
            began = time.perf_counter()
            result = real(*arguments, **options)
            note(arguments, result, time.perf_counter() - began)
            return result

        return patch.object(module, name, called)

    def one_solution(arguments) -> None:
        main = arguments[0]
        held["first"] = {"mean": main.mean[:, 0].copy(), "shift": main.shift[:, 0].copy(), "noise": float(main.noise[0]), "residual": np.array(main.residual[0])}

    def averaged(arguments, result, seconds: float) -> None:
        main, _gaussian, _statistics, prior, _draws, _bytes, _seed, hyperparameters, *_rest = arguments
        held.update(main=main, prior=prior, hyperparameters=hyperparameters[0], solutions=int(result.counts[0]), search=held["search"] + seconds)

    def sampled(arguments, result, seconds: float) -> None:
        held.update(starts=arguments[0], noise=result.noise, search=held["search"] + seconds)

    with ExitStack() as watching:
        watching.enter_context(kept(full_data_fit, "_mode_mixture", averaged, one_solution))
        watching.enter_context(kept(stage2_wiring, "scoring_models", lambda _given, result, _seconds: held.update(scoring=result)))
        # Asked of the fit: where another version is installed too, Python finds there what this one doesn't have.
        if hasattr(stage2_wiring, "fit_from_samples"):
            from sv_pgs import law_learning, learned_fit

            watching.enter_context(kept(law_learning, "learn", lambda _given, result, _seconds: held.update(learned=result)))
            watching.enter_context(kept(learned_fit, "sample_further", sampled))
        yield


def score_of(held: dict, codes: np.ndarray, trained: int, dtype=np.float64) -> dict:
    """What a fit's score is judged by, however the fit came to it. ``codes``: every record's store codes in all people, the ``trained`` ones first."""
    scoring, = held["scoring"]
    rows, learned = np.asarray(scoring.store_rows), held.get("learned")
    columns = (codes[rows].astype(dtype) - scoring.signed_means[:, None].astype(dtype)) / scoring.signed_scales[:, None].astype(dtype)
    starts = {}
    if learned is not None:
        from sv_pgs.law_learning import STARTS

        if learned.means.shape[2] != rows.size:
            raise ValueError(f"the starts' means are of {learned.means.shape[2]} records, the score has {rows.size}")
        starts = dict(zip(STARTS, learned.means.mean(axis=1)))
    return {
        "scored": columns[:, trained:], "package": np.asarray(scoring.coefficients), "rows": rows, "search": held["search"], "solutions": held.get("solutions"),
        "starts": starts, "settled": None if learned is None else bool(learned.verdict.settled), "columns": columns,
    }


def problem_of(held: dict, codes: np.ndarray, covariates: np.ndarray, dtype=np.float64) -> tuple[Problem, dict]:
    """The problem under the prior that the fit searched for, or under the one law that its chains were given. ``covariates`` of the trained people, the intercept among them."""
    rest, trained = score_of(held, codes, covariates.shape[0], dtype), covariates.shape[0]
    if "starts" in held:
        own, laws = held["starts"].trait, held["starts"].laws
        if len(laws) != 1:
            raise ValueError(f"the trait's chains go by {len(laws)} laws, so it has no one problem")
        law, noise, root, trait, squares = laws[0], held["noise"], own.root, own.target, own.squares
        chance = np.where(law.acts, law.acting[:, None], 1.0 - law.acting[:, None])
        # Each record has a class of its own, since its chance to act is its own.
        prior = {"log_density": np.log(chance) + law.log_weight, "class_index": np.arange(law.acting.size), "log_scale": law.log_scale - np.log(own.left), "nodes": law.log_variance}
        first = np.zeros(law.acting.size)
    else:
        from sv_pgs.scale_mixture import class_log_density, log_scale

        main, searched, coefficients = held["main"], held["prior"], held["hyperparameters"].coefficients
        noise, first = held["first"]["noise"], held["first"]["mean"]
        root, trait, squares = main.root[:, 0], main.projected_targets[0], main.member_squares[:, 0]
        prior = {
            "log_density": class_log_density(searched, coefficients), "class_index": np.asarray(searched.class_index), "log_scale": log_scale(searched, coefficients),
            "nodes": np.asarray(searched.log_variance_grid),
        }
    basis = np.linalg.qr(root[:, None] * covariates)[0]
    training = rest.pop("columns")[:, :trained] * root[None, :].astype(dtype)
    training -= ((training @ basis) @ basis.T).astype(dtype)
    problem = Problem(precision=training @ training.T / dtype(noise), score=(training @ trait).astype(np.float64) / noise, first=first, **prior)
    size, settled = np.diag(problem.precision), None
    checks = {"squares": float(np.abs(size * noise / squares - 1.0).max())}
    if "first" in held:
        # The residual is that of the package's means wherever its ascent stopped; its shifts are the products' only as far as the ascent has settled.
        checks["residual"] = float(np.linalg.norm(trait - first @ training - held["first"]["residual"]) / np.linalg.norm(trait))
        settled = float(np.abs(problem.score - problem.precision @ first + size * first - held["first"]["shift"]).max() / np.abs(held["first"]["shift"]).max())
    if max(checks.values()) > 1e-3:
        raise ValueError(f"not the package's problem: {checks}")
    return problem, {**rest, "noise": noise, "shifts": settled, **checks}


def of_correctness(setting: correctness.Setting, seed: int, arm: str = "full", alone: bool = False) -> tuple[Problem | None, dict]:
    """``arm``: with the package's own prior (``full``) or the true one (``oracle``). ``alone``: the score without its problem."""
    from sv_pgs.dosage_store import CODES_PER_DOSAGE

    draw, held = correctness.drawn(setting, seed), {}
    with _watched(held):
        row = correctness.by_the_package(draw, arm)
    if "scoring" not in held:
        raise ValueError(f"no score: {row}")
    codes, covariates = (draw.dosage * CODES_PER_DOSAGE).astype(np.uint8), draw.covariates[: correctness.TRAINED]
    problem, rest = (None, score_of(held, codes, correctness.TRAINED)) if alone else problem_of(held, codes, covariates)
    centred = draw.dosage[:, correctness.TRAINED:] - draw.dosage[:, : correctness.TRAINED].mean(axis=1)[:, None]
    return problem, {**rest, "genetic": draw.effects @ centred, "svs": draw.is_sv[rest["rows"]], "genetic_svs": draw.effects[draw.is_sv] @ centred[draw.is_sv], "converged": bool(row["converged"]), "package_r2": row.get("r2"), "people inside": row.get("people_interval")}


def of_cohort(root: Path, name: str, people: int, arm: str = "full", alone: bool = False) -> tuple[Problem | None, dict]:
    """A trait of ``prior_study.traits`` on real haplotypes, fitted on ``people`` of the cohort's training people, with the prior
    learned (``full``) or the true one (``oracle``). ``alone``: the score without its problem."""
    from benchmarks.prior_study import arms

    cohort, held = arms.Cohort.open(root, "truth", people), {}
    with _watched(held):
        (result,) = arms.fit_arm(cohort, [root / "study" / name], arm)
    if "scoring" not in held or result["scores"] is None:
        raise ValueError(f"no score: {result['meta']}")
    codes = np.concatenate([np.asarray(cohort.codes)[:, cohort.training], np.asarray(cohort.codes)[:, cohort.test]], axis=1)
    problem, rest = (None, score_of(held, codes, cohort.training.size, np.float32)) if alone else problem_of(held, codes, cohort.covariates[cohort.training], np.float32)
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
