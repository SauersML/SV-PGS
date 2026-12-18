"""Many traits of the same people as one job: what one trait costs beside others.

    uv run --with msprime==1.4.5 python -m benchmarks.many_traits cohort WORK [--people 30000] [--records 100000] [--traits 32]
    uv run python -m benchmarks.many_traits fits WORK FIRST COUNT [--missing 0] [--one_ancestry TRAIT...] [--own] [--quantitative] [--seed 1] [--minutes 600] [--parts 3 [--part 1]]
    uv run python -m benchmarks.many_traits sweeps [--people 30000] [--records 32768] [--traits 1 2 4 8 16 32]

``cohort`` simulates the people and yes/no traits, whose shares of cases are ``CASES`` in turn. ``fits`` fits COUNT of them
from number FIRST on as one job and prints a row for each, for ``results/many_traits/fits.tsv``: the trait is its seed, the
job's size its method, and its seconds and memory are the whole job's. A job that was ended goes on from its finished models with the same
command; its seconds are then the last start's. ``--missing`` leaves out people, others for each trait: the
traits take the shares given in turn. The traits of ``--one_ancestry`` were measured in one population only, a quarter of the people, whom the first principal component tells apart. Fits of another ``--seed`` have other random numbers. ``--own``: each trait has the covariates in columns of its own, 0 where it leaves a person out, and one more that no
other has, as a study's cohort does (``all_of_us.cohort``). ``--quantitative``: zeros and ones are fitted as a quantitative trait. ``--parts N``: the traits are
fitted by N jobs, each started with its ``--part`` from 1 on, which can run at the same time, on one machine each; the job without ``--part`` comes after them, brings their models together, fits
what is missing and scores (``all_of_us.mirror.fetch_models``, as a study's jobs do). ``apart`` is how far the trait's scores in new people are from those of its fit alone
(FIRST, 1), if that was run before, as a share of their spread. ``sweeps`` times one mean-field sweep of
so many models over made-up codes on the host, all cores: a row for each number of models, with the median seconds of five
sweeps after the first, which makes the correlations within pieces of records if none has made them.

r2, slope and ``apart`` are about the scores beyond the covariates. What the scores say about the difference between two populations the data
hardly tell, because the covariates explain it as well.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmarks import profile_log
from benchmarks.compare_commits import REPOSITORY, Unfinished, beyond, git, measured, score_beyond
from benchmarks.contest import processor, slope_of_the_log_odds
from benchmarks.simulate import CODES_PER_ALLELE, FREQUENCY_POWER, Size, simulate
from benchmarks.summarize import FITS, table_text

CASES = (0.05, 0.1, 0.2, 0.5)
HERITABILITY = 0.1
"""Of the liability, whose highest values are the cases."""
CAUSAL = 0.01
"""The share of records with an effect."""
TEST = 5_000
ORDERS = 4
"""The random orders in each fit's search for other solutions. The package's own number is 64."""
OWN = ("core_hours_a_trait", "apart", "issues", *profile_log.ROW)
BLOCK = 8_192
"""The records of an LD block."""
COVARIATES, CLASSES, NODES = 8, 7, 138


def cohort(work: Path, people: int, records: int, traits: int) -> None:
    """The people with their store, and every trait's genetic value and labels."""
    from benchmarks.run_commit import store

    size = Size(people, TEST, records, chromosomes=1, megabases=35.0 * records / 100_000, causal=records // 100, heritability=HERITABILITY, early_migration=False)
    simulate(size, 1, work)
    codes, frequency = np.load(work / "codes.npy", mmap_mode="r"), np.load(work / "records.npz")["frequency"]
    rng = np.random.default_rng(20261216)
    effects = np.where(rng.random((records, traits)) < CAUSAL, rng.standard_normal((records, traits)), 0.0)
    effects *= (2.0 * frequency * (1.0 - frequency))[:, None] ** (FREQUENCY_POWER / 2)
    genetic = np.zeros((people + TEST, traits))
    for start in range(0, records, 1_000):
        genetic += (codes[start : start + 1_000].astype(np.float32) / CODES_PER_ALLELE).T @ effects[start : start + 1_000].astype(np.float32)
    genetic *= np.sqrt(HERITABILITY) / genetic.std(axis=0)
    liability = genetic + np.sqrt(1.0 - HERITABILITY) * rng.standard_normal(genetic.shape)
    cases = np.resize(CASES, traits)
    labels = np.column_stack([values > np.quantile(values, 1.0 - share) for values, share in zip(liability.T, cases)])
    np.savez(work / "many.npz", genetic=genetic, labels=labels.astype(np.float64), cases=cases)
    store(work, work)


def missing_share(trait: int, shares: Sequence[float]) -> float:
    """Every four traits, one of each share of cases, begin one share later."""
    return shares[(trait + trait // len(CASES)) % len(shares)]


def who_counts(people: Mapping[str, np.ndarray], trait: int, shares: Sequence[float], one_ancestry: Sequence[int]) -> np.ndarray:
    """The people in the fit of a trait."""
    along = people["covariates"][:, people["covariate_names"].tolist().index("pc1")]
    above = along > (along.min() + along.max()) / 2.0
    there = above if 2 * np.count_nonzero(above) < above.size else ~above
    counted = people["training"] & (np.random.default_rng([20261217, trait]).random(along.size) >= missing_share(trait, shares))
    return counted & there if trait in one_ancestry else counted


def own_columns(covariates: np.ndarray, counted: np.ndarray, first: int) -> tuple[np.ndarray, np.ndarray]:
    """(the columns, which of them each trait has): the covariates and one made up for the trait, for each trait anew and 0 for whoever does not count for it."""
    blocks = []
    for number, own in enumerate(counted.T):
        extra = np.random.default_rng([20261218, first + number]).standard_normal((covariates.shape[0], 1))
        blocks.append(np.where(own[:, None], np.column_stack([covariates, extra]), 0.0))
    return np.column_stack(blocks), np.kron(np.eye(counted.shape[1], dtype=bool), np.ones(covariates.shape[1] + 1, dtype=bool))


def one(work: Path, folder: Path, first: int, count: int, shares: Sequence[float], one_ancestry: Sequence[int], own: bool, quantitative: bool, seed: int, parts: int, part: int | None) -> None:
    """Fit and, but for a ``part``, score; ``folder/found.json`` has the job's counts, and ``folder/scores.npy`` each trait's scores in the new people."""
    from all_of_us.mirror import fetch_models
    from sv_pgs.artifact import model_subset, predict_models
    from sv_pgs.compute_budget import detect_compute_budget
    from sv_pgs.config import TraitType
    from sv_pgs.dosage_store import DosageStore
    from sv_pgs import fit_model
    from sv_pgs.fit_model import FitRequest, fit

    people, labels, budget = np.load(work / "people.npz"), np.load(work / "many.npz")["labels"][:, first : first + count], detect_compute_budget()
    training, covariates, store = people["training"], people["covariates"], DosageStore.open(work / "store")
    counted = np.column_stack([who_counts(people, trait, shares, one_ancestry) for trait in range(first, first + count)])
    names, chosen = tuple(map(str, people["covariate_names"])), np.ones((count, covariates.shape[1]), dtype=bool)
    if own:
        covariates, chosen = own_columns(covariates, counted, first)
        names = tuple(f"trait{first + number}:{name}" for number in range(count) for name in (*names, "own"))
    # Each trait's own fit, without what related traits say about it once all are done (``sv_pgs.related_traits``): alone it has none.
    fit_model.with_relatives = lambda fitted, *_cohort: fitted.scoring
    model_names, restart = tuple(f"trait{first + number}" for number in range(count)), "all" if part is None else f"all.{part}of{parts}"
    if part is None:
        fetch_models(None, folder, "all", restart, range(count))
    model = fit(FitRequest(
        store=store, store_columns=np.arange(training.size), covariates=covariates, covariate_names=names, covariate_columns=chosen, targets=np.where(counted, labels, np.where(training[:, None], np.nan, 0.0)), training=counted,
        model_names=model_names, trait_types=(TraitType.QUANTITATIVE if quantitative else TraitType.BINARY,) * count,
        research_ids=tuple(f"person{row}" for row in range(training.size)), log_variance_offset=None, budget=budget, work_dir=folder / f"work_{restart}",
        restart_dir=folder / "restart" / restart, seed=seed, mode_orders=ORDERS, first_models=None if part is None else model_names[part - 1 :: parts],
    ))
    if model is None:
        return
    scores, fitted = np.full((int((~training).sum()), count), np.nan), [name not in model.failed for name in model.model_names]
    if any(fitted):
        scorable = model_subset(model, [name for name in model.model_names if name not in model.failed])
        scores[:, fitted] = predict_models([scorable], store, np.flatnonzero(~training), covariates[~training], budget).genetic
    np.save(folder / "scores.npy", scores)
    issues = [[] for _trait in range(count)]
    for refusal in model.refusals:
        label, _, reason = refusal.partition(": ")
        issues[int(label.removeprefix("model "))].append(reason)
    (folder / "found.json").write_text(json.dumps({
        "converged": ["failed" if not has else "yes" if met else "no" for has, met in zip(fitted, model.converged)], "issues": ["; ".join(reasons)[:200] for reasons in issues],
    }))


def accuracy(work: Path, trait: int, scores: np.ndarray, alone: np.ndarray | None) -> dict[str, float | None]:
    """How good a trait's scores in the new people are, and how far from those of its fit ``alone``, all beyond the covariates."""
    people, table = np.load(work / "people.npz"), np.load(work / "many.npz")
    new = ~people["training"]
    covariates = people["covariates"][new]
    score, truth = score_beyond(covariates, scores), beyond(covariates, table["genetic"][new, trait])
    square, along = float(score @ score), float(score @ truth)
    found = {"r2": along * abs(along) / (square * float(truth @ truth)) if square else 0.0,
             "slope": slope_of_the_log_odds(covariates, score, table["labels"][new, trait]) if square else None}
    if alone is not None:
        other = score_beyond(covariates, alone)
        found["apart"] = float(np.linalg.norm(score - other) / np.linalg.norm(other))
    return found


def fits(work: Path, first: int, count: int, shares: Sequence[float], one_ancestry: Sequence[int], minutes: float, own: bool, quantitative: bool, seed: int, parts: int, part: int | None) -> None:
    """A row for each trait of one job, also where it failed or its time was over."""
    kind = ("_own" if own else "") + ("_quantitative" if quantitative else "") + ("" if seed == 1 else f"_seed{seed}")
    commit, folder = git("rev-parse", "HEAD"), work / f"{'fits' if parts == 1 else f'parts{parts}'}_{first}_{count}{kind}"
    log = folder / f"fit{'' if part is None else part}.log"
    folder.mkdir(exist_ok=True)
    cases, training, cores = np.load(work / "many.npz")["cases"], np.load(work / "people.npz")["training"], len(os.sched_getaffinity(0))
    job: dict[str, object] = {
        "heritability": HERITABILITY, "trained": "all", "people": int(training.sum()), "records": np.load(work / "codes.npy", mmap_mode="r").shape[0],
        "variants": "all", "method": "alone" if count == 1 else f"{count} at once" + ("" if parts == 1 else f", in {parts} jobs, " + ("the last" if part is None else f"number {part}")), "scored": "all", "cores": cores, "commit": commit, "python": platform.python_version(),
        "processor": processor(),
    }
    try:
        spent, text = measured([sys.executable, "-m", "benchmarks.many_traits", "one", str(work), str(folder), str(first), str(count), "--missing", *map(str, shares), "--one_ancestry", *map(str, one_ancestry), *(["--own"] if own else []), *(["--quantitative"] if quantitative else []), "--seed", str(seed),
                                "--parts", str(parts), *([] if part is None else ["--part", str(part)])], log, REPOSITORY, dict(os.environ), 60.0 * minutes)
        job |= spent | {"core_hours_a_trait": spent["seconds"] * cores / 3600.0 / count}
    except Unfinished:
        text, job["note"] = log.read_text(), f"stopped after {minutes:.0f} minutes"
    except RuntimeError as error:
        text, job["note"] = log.read_text(), "failed: " + re.sub(r"\s+", " ", str(error).splitlines()[-1])[:120]
    if count == 1:
        job |= profile_log.row(text)
    for scratch in folder.glob(f"work_all{'' if part is None else f'.{part}of'}*"):
        shutil.rmtree(scratch, ignore_errors=True)
    done, rows = part is None and (folder / "found.json").exists(), []
    found, scores = (json.loads((folder / "found.json").read_text()), np.load(folder / "scores.npy")) if done else ({}, None)
    for number in range(count) if part is None else range(part - 1, count, parts):
        trait = first + number
        named = ("0 and 1 as quantitative" if quantitative else "yes/no") + f", {cases[trait]:.0%} cases" + (", own covariates" if own else "")
        row = job | {"scenario": named + (f", {missing_share(trait, shares):.0%} missing" if any(shares) else "") + (", one ancestry" if trait in one_ancestry else ""), "seed": trait}
        if done:
            row |= {"converged": found["converged"][number], "issues": found["issues"][number]}
        if done and found["converged"][number] != "failed":
            alone = work / f"fits_{trait}_1{kind}" / "scores.npy"
            row |= accuracy(work, trait, scores[:, number], np.load(alone)[:, 0] if count > 1 and alone.exists() else None)
        rows.append(row)
    print(table_text((*FITS, *OWN), rows), end="", flush=True)


def sweeps(people: int, records: int, traits: list[int]) -> None:
    from sv_pgs.code_products import CodeBlockTile
    from sv_pgs.dual_solve import covariate_whitener
    from sv_pgs.host_kernels import one_processor_free
    from sv_pgs.piece_sweeps import Pieces, PieceSweeps, entering

    rng = np.random.default_rng(1)
    bounds = [(first, min(first + BLOCK, records)) for first in range(0, records, BLOCK)]
    tiles = []
    for first, last in bounds:
        codes = rng.integers(-127, 128, size=(last - first, people), dtype=np.int8)
        tiles.append(CodeBlockTile(codes, codes.mean(axis=1), codes.std(axis=1), np, 1 << 26))
    covariates = np.column_stack([np.ones(people), rng.normal(size=(people, COVARIATES - 1))])
    kept: dict = {}
    source, pieces = SimpleNamespace(kept=lambda: kept), Pieces([np.arange(*bound) for bound in bounds])
    classes = rng.integers(0, CLASSES, records)
    print("people\trecords\ttraits\tcores\tseconds\tseconds_a_trait\tseconds_first")
    with one_processor_free():
        for models in traits:
            roots = np.sqrt(rng.uniform(0.05, 0.25, (models, people)))
            factors = [covariate_whitener(np, covariates * root[:, None]) for root in roots]
            residuals = rng.normal(size=(models, people)) * roots
            for root, factor, residual in zip(roots, factors, residuals):
                basis = (covariates * root[:, None]) @ factor
                residual -= basis @ (basis.T @ residual)
            density = rng.normal(size=(models, CLASSES, NODES))
            nothing = np.zeros((records, models))
            swept = PieceSweeps(source, np.arange(records), np.ones(records), covariates, [entering(
                pieces, masks=roots, residuals=residuals, columns=np.arange(COVARIATES), factors=factors, classes=classes,
                log_density=density - np.log(np.exp(density).sum(axis=2, keepdims=True)),
                grid=np.broadcast_to(np.linspace(-16.0, -2.0, NODES), density.shape), log_scale=nothing,
                squares=np.repeat((roots * roots).sum(axis=1)[None, :], records, axis=0), mean=nothing, shift=nothing,
            )])
            seconds = []
            for _sweep in range(6):
                started = time.perf_counter()
                swept.begin(np.ones(models))
                for (first, _last), tile in zip(bounds, tiles):
                    swept.step(first, tile)
                swept.end()
                seconds.append(time.perf_counter() - started)
            median = float(np.median(seconds[1:]))
            print(f"{people}\t{records}\t{models}\t{len(os.sched_getaffinity(0))}\t{median:.3f}\t{median / models:.4f}\t{seconds[0] - median:.2f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    making, fitting, single = commands.add_parser("cohort"), commands.add_parser("fits"), commands.add_parser("one")
    for command in (making, fitting, single):
        command.add_argument("work", type=Path)
    making.add_argument("--people", type=int, default=30_000)
    making.add_argument("--records", type=int, default=100_000)
    making.add_argument("--traits", type=int, default=32)
    single.add_argument("folder", type=Path)
    for command in (fitting, single):
        command.add_argument("first", type=int)
        command.add_argument("count", type=int)
        command.add_argument("--missing", type=float, nargs="+", default=[0.0], help="the shares of people who do not count for a trait")
        command.add_argument("--one_ancestry", type=int, nargs="*", default=[], metavar="TRAIT", help="the traits that were measured in one population only")
        command.add_argument("--own", action="store_true", help="every trait's covariates in columns of its own")
        command.add_argument("--quantitative", action="store_true", help="fit zeros and ones as a quantitative trait")
        command.add_argument("--seed", type=int, default=1, help="of the fits' random numbers")
        command.add_argument("--parts", type=int, default=1, help="how many jobs share the traits")
        command.add_argument("--part", type=int, default=None, help="which of them this one is, from 1 on; without it the last one, which brings all together")
    fitting.add_argument("--minutes", type=float, default=600, help="the job's time limit")
    sweeping = commands.add_parser("sweeps")
    sweeping.add_argument("--people", type=int, default=30_000)
    sweeping.add_argument("--records", type=int, default=32_768)
    sweeping.add_argument("--traits", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    given = parser.parse_args()
    if given.command == "cohort":
        cohort(given.work, given.people, given.records, given.traits)
    elif given.command == "fits":
        fits(given.work, given.first, given.count, given.missing, given.one_ancestry, given.minutes, given.own, given.quantitative, given.seed, given.parts, given.part)
    elif given.command == "one":
        one(given.work, given.folder, given.first, given.count, given.missing, given.one_ancestry, given.own, given.quantitative, given.seed, given.parts, given.part)
    else:
        sweeps(given.people, given.records, given.traits)


if __name__ == "__main__":
    main()
