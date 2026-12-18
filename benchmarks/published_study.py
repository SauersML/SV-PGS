"""What a published study adds to a disease's fit, on made-up traits whose genetic values are known.

    python -m benchmarks.published_study COHORT STORE [--settings genome region] [--cases .01 .05] [--draws 0 2] [--fits nothing related] [--columns in_exon]

COHORT is a folder of ``law_test``, STORE its genotypes. Prints a line for each fit.

The study is one of other people with the same linkage: its trait has effects that correlate ``ACROSS`` with the disease's, in the same acting records, and noise of its own as large as makes its people
worth ``study`` measured ones. Its published effects are their posterior means under their true law, by the package's chains. A second study, of a trait that has nothing to do with the disease, is published in
the same way. Two settings:

- ``genome``: the cohort's records are a small part of a genome that has a heritability of ``WHOLE`` on the liability scale in 1,300 acting variants, and have their share of it, so as much to find as in
  real traits. The other parts are one normal number of each person, and so are their published scores, which explain ``KNOWN`` of the genetic value that they were made for: what
  ``results/few_cases_sources`` calculates for a study with 10,000 cases.
- ``region``: all of the heritability, ``DENSE``, is in the cohort's records, where the people's own data have much to say too.

The disease is fitted without a study, with the related one, with it and the size of its effects as a column of the law (``size_of``), and with the other one in the same way; and by what ``sv-pgs fit`` does,
without a published score, with each of the two, and with the unrelated one on a trait without genetics (``SILENT``). ``r2`` is with the true genetic value of the people outside the fit, beyond the covariates, ``here`` that with the part of it
which the cohort's records have. ``slope``: what the genetic value, on the log odds, goes up by where the score goes up by 1. ``covered``: how many of these people have their genetic value within the fit's
``RANGE``, ``covered_top`` that among the tenth with the highest scores, and ``width`` how wide it is on average beside the range of the genetic values themselves. The genetic value is there without what no record of the
fit or the study shows, which a fit can't know of; a draw of the effects and one of the study's weight are put together as if they were independent, so a range can be too wide, and the law is held at its posterior's mean. Beside the fits stand each published score alone, with the weight that the fit's
people give it; ``line``, the best that any two weights of the related study's score and the finished fit without it can do, which needs the truth; and ``ridge`` with the true heritability, where COHORT has
the products of all records."""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import norm

from benchmarks import law_test
from benchmarks.averages.learn_on_genotypes import Engine, columns_of, on_genotypes, opened
from benchmarks.averages.same_people import r2_of
from benchmarks.judge import beyond, score_beyond
from benchmarks.law_test import commit
from benchmarks.prior_regions import SEED, Problem, codes_of
from benchmarks.published_weights import said, weights_of
from benchmarks.simulate import CODES_PER_ALLELE
from sv_pgs import effect_law, law_learning
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.config import TraitType
from sv_pgs.fit_model import DRAW_COUNT, FitRequest, fit
from sv_pgs.model_acceptance import found_nothing

WHOLE, DENSE, KNOWN, ACROSS = 0.5, 0.05, 0.44, 0.9
RECORDS = 100_000 * 3_000 / 35
"""The records of a genome that is like the cohorts."""
FORMS = {"genome": (1_300 / RECORDS, 1.0, -0.5, law_test.USEFUL), "region": law_test.DENSE}
STUDY = {"genome": 11_800, "region": 7_000}
BURN, KEPT = 2, 8
RANGE = 0.9
FITS = {"nothing": ("nothing", [], False), "related": ("related", [0], False), "related_sizes": ("related", [0], True), "unrelated_sizes": ("unrelated", [1], True)}
"""Of each fit: the study beside it, its column among the published scores, and whether the law has the sizes of its effects."""
BY_PACKAGE = {"package": ("package without a study", None), "package_related": ("package with the related study", 0), "package_unrelated": ("package with the unrelated study", 1)}
"""The same with what ``sv-pgs fit`` does (``by_package``): the name of each and the study's column among the published scores."""
SILENT = "package_silent"
"""``sv-pgs fit`` with the unrelated study's score on a trait without any genetic part, the disease dealt out anew among the people: does it say that it found nothing?"""


def values_of(problem: Problem, effects: np.ndarray) -> np.ndarray:
    """Everybody's scores by ``effects`` per allele [records, scores], beyond their means."""
    acting, everybody = np.flatnonzero(np.any(effects != 0.0, axis=1)), np.arange(problem.store.n_samples)
    values = np.zeros((everybody.size, effects.shape[1]))
    for part, codes in codes_of(problem.store, acting, everybody):
        values += codes.astype(np.float32).T @ (effects[acting[part]] / CODES_PER_ALLELE).astype(np.float32)
    return values - values.mean(axis=0)


def nodes(engine: Engine, chance: np.ndarray, variance: np.ndarray) -> effect_law.Nodes:
    """The law in which a record of the store acts with this ``chance``, its effect per allele then of this ``variance``, on a measured trait."""
    rows, numbers = engine.rows, law_learning.NUMBERS
    own = variance[rows] * np.square(engine.scales / CODES_PER_ALLELE) * engine.left
    return effect_law.Nodes(
        np.clip(chance[rows], 1e-12, 1.0 - 1e-12), np.log(np.maximum(own, 1e-30)), np.array([False, True]), np.zeros(2), np.array([-16.0, 0.0]), np.zeros((numbers, 2)), np.zeros((numbers, 2)),
    )


def per_allele(engine: Engine, records: int, means: np.ndarray) -> np.ndarray:
    whole = np.zeros(records)
    whole[engine.rows] = means.reshape(-1, engine.rows.size).mean(axis=0) / engine.scales * CODES_PER_ALLELE
    return whole


def size_of(effects: np.ndarray, spread: np.ndarray) -> np.ndarray:
    """How large each published effect is, for the law of what it leaves: the log of its square per standard deviation, above the square of what they are on average. A study says nothing about the
    effects that it couldn't see, so all of those far below the average are one."""
    size = np.abs(effects) * np.sqrt(spread)
    return np.log1p(np.square(size / size.mean()))


def published(problem: Problem, effects: np.ndarray, chance: np.ndarray, variance: np.ndarray, study: float, seed: int, rng: np.random.Generator) -> np.ndarray:
    """The posterior means per allele of a study's ``effects`` under their true law."""
    noise = np.sqrt(problem.training.size / study) * rng.standard_normal(problem.store.n_samples)
    found: list[np.ndarray] = []

    def work(engine: Engine) -> None:
        chains = law_learning.under(engine.trait, nodes(engine, chance, variance), seed=seed)
        found.append(per_allele(engine, chance.size, law_learning.averaged(chains, BURN, KEPT)))

    on_genotypes(replace(problem, values=values_of(problem, effects[:, None])[:, 0] + noise), SEED, work)
    return found[0]


def sampled(starts: law_learning.Starts) -> tuple[np.ndarray, np.ndarray]:
    """The effects' means as ``law_learning.averaged`` has them, and all chains' effects after each read that counts for them [draws, records of the fit]."""
    states = []
    starts.turn()
    for read in range(BURN + KEPT):
        starts.read(keep=read >= BURN)
        if read >= BURN:
            states.append(starts.moving.states().copy())
    return starts.means(), np.concatenate(states)


def ends(draws: np.ndarray) -> np.ndarray:
    """The ``RANGE`` of each person's ``draws`` [people, draws]. Weibull's quantiles have the next draw between them as often as they say, however few there are."""
    return np.quantile(draws, [0.5 - 0.5 * RANGE, 0.5 + 0.5 * RANGE], axis=1, method="weibull")


def held(truth: np.ndarray, score: np.ndarray, draws: np.ndarray) -> dict[str, float]:
    """How often the range of each person's ``draws`` (``ends``) has the ``truth``, and its width."""
    low, high = ends(draws)
    inside, top = (low <= truth) & (truth <= high), score >= np.quantile(score, 0.9)
    return {"covered": round(float(inside.mean()), 4), "covered_top": round(float(inside[top].mean()), 4), "width": round(float((high - low).mean() / (2.0 * norm.ppf(0.5 + 0.5 * RANGE) * truth.std())), 4)}


def fitted(problem: Problem, outside: np.ndarray | None, columns: list[str], seed: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """The package's learner on the disease: its effects' means per allele, draws of them [records, draws], and what it says of itself. ``outside``: the log odds that everybody has from published scores."""
    found: list[tuple[np.ndarray, np.ndarray, dict]] = []

    def work(engine: Engine) -> None:
        _design, own, base = columns_of(problem, engine, columns)
        trait = engine.trait if outside is None else replace(engine.trait, outside=outside[problem.training])
        learned = law_learning.learn(trait, own, base, seed=seed)
        learned.chains.hold_at([one["numbers"] for one in learned.laws])
        means, states = sampled(learned.chains)
        records = problem.records["kind"].size
        draws = np.zeros((records, len(states)))
        draws[engine.rows] = (states / engine.scales * CODES_PER_ALLELE).T
        found.append((per_allele(engine, records, means), draws, {"rounds": learned.laws[0]["rounds"], "settled": learned.verdict.settled}))

    on_genotypes(problem, SEED, work)
    return found[0]


def by_package(problem: Problem, score: np.ndarray | None, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """What ``sv-pgs fit`` makes of the disease: its effects' means per allele and draws of them [records, draws], draws of the weight of the published ``score``, their mean first, and what it says of
    itself. The command has a published score as one more covariate and then puts its weight into the effects (``published_parts``), which changes no prediction, so here it stays a covariate."""
    people, records = problem.store.n_samples, problem.records["kind"].size
    training = np.zeros((people, 1), dtype=bool)
    training[problem.training] = True
    covariates = problem.covariates if score is None else np.column_stack([problem.covariates, score / score.std()])
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        model = fit(FitRequest(
            store=problem.store, store_columns=np.arange(people), covariates=covariates, covariate_names=tuple(f"covariate{number}" for number in range(covariates.shape[1])),
            covariate_columns=np.ones((1, covariates.shape[1]), dtype=bool), targets=problem.values[:, None], training=training, model_names=("disease",), trait_types=(TraitType.BINARY,),
            research_ids=tuple(map(str, range(people))), log_variance_offset=None, budget=detect_compute_budget(), work_dir=Path(folder), seed=seed,
        ))
        assert model is not None
        own, = model.scoring
        effects = np.column_stack([own.coefficients, np.asarray(own.posterior_draws.effects)]) / own.signed_scales[:, None] * CODES_PER_ALLELE
        whole = np.zeros((records, effects.shape[1]))
        whole[own.store_rows] = effects
        unsure = np.sqrt(np.square(own.covariate_spread[-1]).sum()) * np.random.default_rng(seed).standard_normal(DRAW_COUNT)
        weights = np.zeros(1 + DRAW_COUNT) if score is None else np.append(own.alpha[-1], own.covariate_draws[-1] + unsure) / score.std()
        return whole[:, 0], whole[:, 1:], weights, {"settled": bool(model.converged[0]), "found_nothing": bool(found_nothing(model.certificate)[0]), "failed": model.failed}


def ridge(folder: Path, problem: Problem, left: np.ndarray, explained: float) -> np.ndarray:
    """Every record's effect per allele from one normal law per standard deviation, on zeros and ones, with the true variance that they ``explained``."""
    covariates = np.column_stack([np.ones(problem.training.size), problem.covariates[problem.training]])
    values, rows = beyond(covariates[:, 1:], problem.values[problem.training]), np.arange(left.size)
    score = np.concatenate([codes.astype(np.float32) @ values.astype(np.float32) for _part, codes in codes_of(problem.store, rows, problem.training)]).astype(np.float64) / CODES_PER_ALLELE
    varies, noise = left > law_test.ROUNDING, float(values.var())
    products = np.array(np.load(folder / "gram.npy", mmap_mode="r"), dtype=np.float64)
    products[rows, rows] += np.where(varies, left, 1.0) * noise * np.count_nonzero(varies) / explained
    return np.where(varies, np.linalg.solve(products, score), 0.0)


def study(folder: Path, problem: Problem, setting: str, cases: float, draw: int, columns: list[str], wanted: list[str]) -> None:
    given = np.load(folder / "spreads.npz")
    spread, left = given["spread"], given["left"]
    rng = np.random.default_rng([SEED, 5, list(FORMS).index(setting), draw])
    chance, size, by_frequency = law_test.true_parts(problem.records, spread, FORMS[setting])
    here = WHOLE * chance.size / RECORDS if setting == "genome" else DENSE
    elsewhere = WHOLE - here if setting == "genome" else 0.0
    variance = size * by_frequency
    variance *= here / float(chance @ (variance * left))
    people = problem.store.n_samples

    def effects(acts: np.ndarray) -> np.ndarray:
        return np.where(acts, rng.standard_normal(chance.size) * np.sqrt(variance), 0.0)

    acting, others = (rng.random(chance.size) < chance for _trait in range(2))
    of_study = effects(acting)
    own = ACROSS * of_study + np.sqrt(1.0 - ACROSS**2) * effects(acting)
    known, rest = np.sqrt(KNOWN * elsewhere) * rng.standard_normal((2, people)), np.sqrt((1.0 - KNOWN) * elsewhere) * rng.standard_normal(people)
    apart = np.sqrt((1.0 - ACROSS**2) * elsewhere) * rng.standard_normal(people)
    of_records = [published(problem, one, chance, variance, STUDY[setting], draw, rng) for one in (of_study, effects(others))]
    scores = values_of(problem, np.column_stack(of_records)) + known.T
    in_records = values_of(problem, own[:, None])[:, 0]
    genetic = in_records + ACROSS * (known[0] + rest) + apart
    covariates, noise = problem.covariates, np.sqrt(1.0 - here - elsewhere) * rng.standard_normal(people)
    liability = genetic + 0.2 * covariates[:, 0] + 0.2 * (covariates[:, 1] - 0.5) + noise
    disease = replace(problem, values=(liability > np.quantile(liability[problem.training], 1.0 - cases)).astype(np.float64), genetic=genetic)
    labels, counted = disease.values[problem.training], np.ones(problem.training.size, dtype=bool)
    design = np.column_stack([np.ones(counted.size), covariates[problem.training]])
    test, outside = covariates[problem.test], disease.test
    truth, part = beyond(test, genetic[outside]), beyond(test, in_records[outside])
    odds = norm.pdf(norm.isf(cases)) / (cases * (1.0 - cases)) / liability.std()

    def told(method: str, score: np.ndarray, **more: object) -> None:
        own_score = score_beyond(test, score[outside])
        slope = odds * float(truth @ own_score) / float(own_score @ own_score) if own_score.any() else float("nan")
        with np.errstate(invalid="ignore"):
            numbers = {"r2": round(r2_of(own_score[None], truth), 5), "here": round(r2_of(own_score[None], part), 5), "slope": round(slope, 3)}
        row = {"setting": setting, "cases": int(labels.sum()), "people": counted.size, "draw": draw, "method": method, **numbers, **more}
        print("ROW", json.dumps(row), flush=True)

    fits = {}
    for name, columns_used, sized in (FITS[one] for one in wanted if one in FITS):
        began, known_part, more = time.perf_counter(), None, {}
        # What the records of the fit, and those of a related study beside it, can show of the genetic value.
        shown = in_records + ACROSS * known[0] if 0 in columns_used else in_records
        if columns_used:
            found = weights_of([said(labels, design, scores[problem.training][:, columns_used], counted, yes_no=True)], scores[problem.training][:, columns_used], DRAW_COUNT, draw)
            known_part = scores[:, columns_used] @ found.mean[0]
            # What the weight should be on average: the slope of the genetic value on the score, on the log odds.
            right = odds * float(genetic @ scores[:, columns_used[0]]) / float(np.square(scores[:, columns_used[0]]).sum())
            more = {"weight": round(float(found.mean[0, 0]), 3), "error": round(float(found.draws[0, 0].std()), 3), "right": round(right, 3), "chance": round(float(found.chance[0, 0]), 3)}
            if not (name == "related" and sized):
                told(f"{name} study alone", known_part, **more)
        given_records = replace(disease, records=disease.records | {"published_size": size_of(of_records[columns_used[0]], spread)}) if sized else disease
        means, draws, notes = fitted(given_records, known_part, [*columns, *(["published_size"] if sized else [])], draw)
        fits[name] = values_of(problem, means[:, None])[:, 0]
        total = fits[name] if known_part is None else fits[name] + known_part
        method = f"fit with the {name} study" + (" and its sizes" if sized else "") if columns_used else "fit without a study"
        each = values_of(problem, draws)[outside]
        if columns_used:
            each += scores[outside][:, columns_used] @ found.draws[0][:, np.linspace(0, DRAW_COUNT - 1, draws.shape[1]).round().astype(int)]
        ranges = held(odds * beyond(test, shown[outside]), score_beyond(test, total[outside]), beyond(test, each))
        told(method, total, **more, **ranges, **notes, seconds=round(time.perf_counter() - began, 1))
    for method, column in (BY_PACKAGE[one] for one in wanted if one in BY_PACKAGE):
        began, score = time.perf_counter(), None if column is None else scores[:, column]
        means, draws, weights, notes = by_package(disease, score, draw)
        total, each = values_of(problem, means[:, None])[:, 0], values_of(problem, draws)[outside]
        shown, more = in_records, {}
        if score is not None:
            total, each = total + weights[0] * score, each + np.outer(score[outside], weights[1:])
            shown = in_records + ACROSS * known[0] if column == 0 else in_records
            more = {"weight": round(float(weights[0]), 3), "error": round(float(weights[1:].std()), 3)}
        ranges = held(odds * beyond(test, shown[outside]), score_beyond(test, total[outside]), beyond(test, each))
        told(method, total, **more, **ranges, **notes, seconds=round(time.perf_counter() - began, 1))
    if SILENT in wanted:
        silent = replace(disease, values=np.random.default_rng([SEED, 6, draw]).permutation(disease.values))
        _means, draws, weights, notes = by_package(silent, scores[:, 1], draw)
        low, high = ends(beyond(test, values_of(problem, draws)[outside] + np.outer(scores[outside, 1], weights[1:])))
        # Everybody's genetic value is 0, and so many of the ranges would have it, if the fit gave them.
        row = {"setting": setting, "cases": int(silent.values[problem.training].sum()), "people": counted.size, "draw": draw, "method": SILENT, "weight": round(float(weights[0]), 3)}
        print("ROW", json.dumps(row | {"error": round(float(weights[1:].std()), 3), "covered": round(float(np.mean((low <= 0.0) & (0.0 <= high))), 4), **notes}), flush=True)
    if "nothing" in fits:
        pair = np.column_stack([scores[:, 0], fits["nothing"]])
        apart_of = np.column_stack([score_beyond(test, one[outside]) for one in pair.T])
        told("line", pair @ np.linalg.lstsq(apart_of, truth, rcond=None)[0])
    if (folder / "gram.npy").exists():
        told("ridge", values_of(problem, ridge(folder, disease, left, here * (odds * cases * (1.0 - cases)) ** 2)[:, None])[:, 0])


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("--settings", nargs="+", default=list(FORMS), choices=list(FORMS))
    parser.add_argument("--cases", nargs="+", type=float, default=[0.01, 0.05])
    parser.add_argument("--draws", nargs=2, type=int, default=[0, 2])
    parser.add_argument("--fits", nargs="+", default=[*FITS, *BY_PACKAGE, SILENT], choices=[*FITS, *BY_PACKAGE, SILENT])
    parser.add_argument("--columns", nargs="*", default=[])
    given = parser.parse_args(arguments)
    print("COMMIT", commit(), flush=True)
    any_trait = next(name for name in np.load(given.cohort / "traits.npz").files if not name.startswith(("genetic_", "slope_")))
    with opened(given.cohort, given.store, any_trait) as problem:
        for draw in range(*given.draws):
            for setting in given.settings:
                for cases in given.cases:
                    study(given.cohort, problem, setting, cases, draw, given.columns, given.fits)


if __name__ == "__main__":
    main()
