"""Studies on which the package may lose against another method, and its fits there. ``yardstick``, ``learned_laws`` and ``compare`` run them.

A study is one of ``benchmarks/drivers.py`` with more ways to go wrong (``PLAIN``). Every trait gets the scores of the package, of ridge
regression with one variance per allele and with one per standard deviation, of LDpred2-auto (``benchmarks/methods.py``) and of the elastic
net (``benchmarks/rivals.py``). Their R and LDAK must be on the PATH.

Every trait is fitted by itself, so that one that fails costs no other. A failed fit has an r2 of 0. A fit that reaches its limit or
crashes has no score. It says nothing about accuracy, so it is counted by itself and never as a loss.
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import json
import math
import pickle
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import stdev

import numpy as np
from scipy.special import ndtr

from benchmarks import drivers, failures, machine, profile_log, side_by_side
from benchmarks.prior_study.exact_reml import fit_exact_gaussian
from benchmarks.studies import Study, judged

PLAIN = {"equal": 0.0, "huge": 0.0, "step": 1.0, "copies": 0.0, "apart": 0.0, "useless": 1}
"""What these studies add to those of ``drivers``, each switched off. ``equal``: the share of the causal records whose effects all have
the size that the others have on average.
``huge``: the share of the genetic variance in one common variant. ``step``: how many times larger an effect's variance is below a minor
allele frequency of ``STEP_AT`` than above, which no smooth curve over frequency follows. ``copies``: the share of the SVs that are near
copies of a neighbour (r2 about .94), as most common deletions are. ``apart``: one less the correlation of effects between populations.
``useless``: annotations that say nothing."""
MIDDLE = {"people": 5_000, "records": 2_500, "heritability": 0.1, "causal": 0.1, "sv_variance": 0.2, "frequency_power": -0.4, "density": 500.0, "cases": 0.0,
          "annotation": 0.5, "sv_error": 0.1, "minority": 0.2, "traits": 2, **PLAIN}
"""The setting that all others change."""
REAL = {"people": 8_000, "records": 5_000, "traits": 4, "sv_variance": None, "frequency_power": -0.5}
"""What the settings share that are cut-outs of a real trait's genome (``yardstick.per_piece``): SVs act like other records."""
SETTINGS: dict[str, dict[str, float | None]] = {
    "middle": {},
    "few_cases_polygenic": {"people": 8_000, "cases": 0.02, "causal": 1.0, "heritability": 0.4},
    "few_cases_sparse": {"people": 8_000, "cases": 0.02, "causal": 0.01, "heritability": 0.4},
    "all_causal": {"causal": 1.0},
    "all_causal_weak": {"causal": 1.0, "heritability": 0.02},
    "one_size": {"equal": 1.0},
    "sv_copies": {"copies": 1.0, "sv_variance": 0.6, "density": 2_000.0},
    "strong_ld_rare_large": {"density": 2_000.0, "frequency_power": -1.0, "causal": 0.5},
    "strong_ld_rare_larger": {"density": 2_000.0, "frequency_power": -0.7, "causal": 0.5},
    "strong_ld_usual": {"density": 2_000.0, "frequency_power": -0.4, "causal": 0.5},
    "strong_ld_flat": {"density": 2_000.0, "frequency_power": 0.0, "causal": 0.5},
    "step_at_frequency": {"step": 100.0},
    "one_huge": {"huge": 0.7, "causal": 1.0},
    "near_zero": {"heritability": 0.004},
    "near_one": {"heritability": 0.9, "causal": 0.3},
    "ancestries_apart": {"apart": 0.6, "minority": 0.6},
    "useless_annotations": {"useless": 20, "annotation": 0.0},
    "huge_in_weak": {"huge": 0.6, "heritability": 0.005},
    "huge_in_weak_useless": {"huge": 0.6, "heritability": 0.005, "useless": 18},
    "huge_in_weak_as_found": {"people": 5_230, "records": 3_490, "heritability": 0.00433, "causal": 0.148, "sv_variance": 0.147, "frequency_power": -0.287, "density": 227.0,
                              "annotation": 1.2, "sv_error": 0.204, "minority": 0.0843, "huge": 0.602, "step": 31.4, "apart": 0.582, "useless": 18},
    "real_disease": REAL | {"cases": 0.1, "causal": 0.00675, "heritability": 0.00858},
    "real_measured": REAL | {"causal": 0.0162, "heritability": 0.00867},
    "real_most_polygenic": REAL | {"causal": 0.0675, "heritability": 0.0236},
    "real_few_cases": REAL | {"cases": 0.02, "causal": 0.00176, "heritability": 0.0137},
    "real_strong_ld": REAL | {"density": 2_000.0, "causal": 0.00504, "heritability": 0.0027},
    "few_cases_strong": {"people": 4_200, "cases": 0.02, "causal": 0.9, "heritability": 0.8},
}
"""What each changes in ``MIDDLE``: first the places where the package was expected to lose, then what a search over all of these numbers
found. ``real_``: with the numbers of real traits."""
STEP_AT, COPY_ERROR, COPIED_FROM = 0.02, 0.03, 0.02
CONFIRM_SEEDS = 1_000_000
"""The first seed. The search that found some of the settings had others, so that its luck isn't in these studies."""
OUTSIDE = ("ldpred2", "elastic")
RIVALS = ("ridge", "ridge_per_sd", *OUTSIDE)
LIMIT, MOST = 1_200, int(drivers.KNOBS["people"][1]) + drivers.TEST

Knobs = Mapping[str, float | None]


def simulate(knobs: Knobs, seed: int) -> Study:
    """The study of ``drivers`` with what ``PLAIN`` names. Its traits have noise of their own, the same for every setting of a seed."""
    base = drivers.simulate({name: knobs[name] for name in drivers.KNOBS}, seed)
    draws = [np.random.default_rng([drivers.SEED, seed, 10 + stream]) for stream in range(6)]
    codes, genotypes, records = base.codes.copy(), base.genotypes.copy(), dict(base.records)
    count, people = genotypes.shape
    structural, quality, spread = records["kind"] >= drivers.SVS, records["quality"].copy(), base.spread.copy()

    sources = np.flatnonzero(~structural & (np.minimum(records["frequency"], 1 - records["frequency"]) > COPIED_FROM))
    for row in np.flatnonzero(structural & (draws[0].random(count) < knobs["copies"])):
        near = sources[np.abs(sources - row).argmin()]
        whose = np.where(draws[1].random(people) < COPY_ERROR, draws[1].permutation(people), np.arange(people))
        codes[row], genotypes[row], quality[row], spread[row] = codes[near, whose], genotypes[near, whose], quality[near], spread[near]
    frequency = genotypes.mean(axis=1) / 2
    records |= {"quality": quality, "frequency": frequency}
    names = [f"useless_{number}" for number in range(1, int(knobs["useless"]))]
    records |= {name: draws[2].normal(size=count) for name in names} | {"annotation_names": np.concatenate([records["annotation_names"], np.array(names, dtype=str)])}

    minor = np.minimum(frequency, 1 - frequency)
    variance = base.variance * np.where(minor < STEP_AT, knobs["step"], 1.0)
    variance *= (1 - knobs["huge"]) * knobs["heritability"] / np.sum(base.causal * variance * spread)
    sizes = np.divide(base.effects, np.sqrt(base.variance), out=np.zeros_like(base.effects), where=base.variance > 0)
    effects = np.where(draws[3].random(sizes.shape) < knobs["equal"], np.sign(sizes), sizes) * np.sqrt(variance)
    other = np.abs(effects) * np.sign(draws[3].standard_normal(effects.shape))
    elsewhere = (1 - knobs["apart"]) * effects + math.sqrt(1 - (1 - knobs["apart"]) ** 2) * other
    genetic = np.where(populations(knobs, seed)[:, None] == "CEU", (effects @ genotypes).T, (elsewhere @ genotypes).T)
    if knobs["huge"]:
        single = draws[4].choice(np.flatnonzero(minor > 0.1), size=effects.shape[0])
        genetic += (genotypes[single] * np.sqrt(knobs["huge"] * knobs["heritability"] / genotypes[single].var(axis=1))[:, None]).T
    genetic -= genetic.mean(axis=0)

    known = genetic + (0.2 * base.covariates[:, 0] + 0.2 * (base.covariates[:, 1] - 0.5))[:, None]
    rest, risk = math.sqrt(1 - knobs["heritability"]), None
    traits = known + rest * draws[5].standard_normal((int(drivers.KNOBS["traits"][1]), MOST))[: known.shape[1], kept(knobs)].T
    if knobs["cases"]:
        level = np.quantile(traits, 1 - knobs["cases"], axis=0)
        traits, risk = (traits > level).astype(float), ndtr((known - level) / rest)
    noise = rest**2 + float(np.sum(base.causal * variance * spread * (1 - quality)))
    return dataclasses.replace(base, codes=codes, genotypes=genotypes, records=records, traits=traits, genetic=genetic, risk=risk, effects=effects, variance=variance, spread=spread, noise=noise)


def kept(knobs: Knobs) -> np.ndarray:
    """Which of the people drawn are in the study."""
    return np.r_[: int(knobs["people"]), MOST - drivers.TEST : MOST]


def populations(knobs: Knobs, seed: int) -> np.ndarray:
    """The population of each person of the study, as ``drivers.simulate`` puts them in order."""
    small = round(knobs["minority"] * MOST / 2)
    order = np.random.default_rng([drivers.SEED, seed, 0]).permutation(MOST)
    return np.repeat(["YRI", "CEU", "CHB"], [small, MOST - 2 * small, small])[order][kept(knobs)]


def rivals(study: Study, threads: int) -> dict[str, list[dict[str, object]]]:
    """The other methods' scores of each trait."""
    from benchmarks.best_score import RIDGE_DRAWS

    training, traits = study.training, range(study.traits.shape[1])
    dosages = study.codes.astype(np.float32) / 127
    dosages -= dosages[:, :training].mean(axis=1, keepdims=True)
    covariates, found = np.column_stack([np.ones(training), study.covariates[:training]]), {}
    for name, scale in (("ridge", 1.0), ("ridge_per_sd", 1 / np.maximum(dosages[:, :training].std(axis=1, keepdims=True), 1e-3))):
        started, scaled = time.perf_counter(), (dosages * scale).astype(np.float32)
        fit = fit_exact_gaussian(scaled[:, :training], covariates, study.traits[:training], RIDGE_DRAWS, drivers.SEED)
        found[name] = [judged(study, trait, fit.effects[:, trait, 0] @ scaled[:, study.held]) for trait in traits]
        found[name][0]["seconds"] = time.perf_counter() - started
    return found | {method: [outside(method, study, trait, threads) for trait in traits] for method in OUTSIDE}


def outside(method: str, study: Study, trait: int, threads: int) -> dict[str, object]:
    """Another program's score of one trait. Where it gives none, everybody has the same score, and ``why`` says so."""
    from benchmarks.methods import fit_and_score

    started = time.perf_counter()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        cohort = Path(directory)
        np.save(cohort / "codes.npy", study.codes)
        np.savez(cohort / "records.npz", **study.records)
        np.savez(cohort / "people.npz", covariates=study.covariates, training=np.arange(study.traits.shape[0]) < study.training)
        np.savez(cohort / "traits.npz", trait=study.traits[:, trait])
        try:
            score = fit_and_score(method, "trait", cohort, threads)["genetic_mean"]
        except (subprocess.CalledProcessError, ValueError) as error:
            return {"r2": 0.0, "slope": math.nan, "why": str(error)[:200], "seconds": time.perf_counter() - started}
    return judged(study, trait, score) | {"seconds": time.perf_counter() - started}


def alone(study: Study, trait: int) -> Study:
    """The study with one of its traits."""
    return dataclasses.replace(study, traits=study.traits[:, [trait]], genetic=study.genetic[:, [trait]], risk=None if study.risk is None else study.risk[:, [trait]], effects=study.effects[[trait]])


def engine(path: Path, limit: int, law: str = "learned") -> None:
    """The package's fits of the study in the file ``path``, one for each trait, by the package in the working directory, printed as one JSON line.
    ``law``: ``drivers.package``'s."""
    import sv_pgs

    if Path(sv_pgs.__file__).resolve().parents[1] != Path.cwd().resolve():
        raise SystemExit("this isn't the package of the working directory")
    with open(path, "rb") as handle:
        study = pickle.load(handle)
    print(json.dumps([fitted(alone(study, trait), path.with_name(f"kept{trait}.npz"), limit, law) for trait in range(study.traits.shape[1])]))


def fitted(study: Study, keep: Path, limit: int, law: str = "learned") -> dict[str, object]:
    """One trait's fit. One that the package calls failed has no genetic effects: its r2 is 0, and ``refusals`` says why. One that is stopped
    at the limit or crashes has no score: ``why`` says so, and ``log`` how many rounds and sweeps it had made. Both keep the ``last`` lines of their log."""
    import sv_pgs.config
    InputError = getattr(sv_pgs.config, "InputError", ())

    started = time.perf_counter()
    try:
        with drivers.at_most(limit):
            found, = drivers.package(study, False, keep, *([law] if law != "learned" else []))
    except (Exception, drivers.Stopped) as error:
        log = gzip.decompress(keep.with_suffix(".log.gz").read_bytes()).decode()
        found = {"r2": 0.0, "slope": math.nan, "seconds": time.perf_counter() - started, "log": profile_log.row(log), "last": log.splitlines()[-30:]}
        reason = " ".join(f"{type(error).__name__}: {error}".split())[:300]
        if isinstance(error, InputError):
            return found | {"converged": "failed", "refusals": [reason]}
        print(log, file=sys.stderr)
        traceback.print_exc()
        return found | {"why": reason if isinstance(error, drivers.Stopped) else failures.told(error)}
    return found


def one(knobs: Knobs, seed: int, engines: Mapping[str, str], threads: int, limit: int, others: Mapping[str, list] | None = None, laws: Mapping[str, str] | None = None) -> dict[str, object]:
    """One study's line: its setting, every method's scores and every engine's fits. ``laws``: which of ``drivers.LAWS`` an engine fits under, where it isn't the learned one. ``others`` are the other methods' scores where they are known already,
    with the genetic variances of the study that they belong to."""
    laws = laws or {}
    if not {"true", "flat"}.isdisjoint(laws.values()) and any(knobs[name] for name in ("cases", "equal", "huge", "apart")):
        raise SystemExit("a fit takes the law of a measured trait only, and only where one normal law drew the effects")
    study = simulate(knobs, seed)
    if others and not np.allclose(study.genetic.var(axis=0), others["genetic_variance"], rtol=1e-4):
        raise SystemExit(f"study {seed} is not the one whose scores are stored; msprime 1.3.4 and numpy 1.26.4 made that one")
    row: dict[str, object] = {"knobs": dict(knobs), "seed": seed, "genetic_variance": study.genetic.var(axis=0).tolist(), "cases": study.traits[: study.training].sum(axis=0).tolist() if knobs["cases"] else None,
                              **(rivals(study, threads) if others is None else {name: others.get(name, []) for name in RIVALS}),
                              "engines": {}}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        path = Path(directory) / "study"
        with open(path, "wb") as handle:
            pickle.dump(study, handle)
        del study
        for name, checkout in engines.items():
            ended = subprocess.run([sys.executable, "-m", "benchmarks.hunt", "engine", str(path), "--limit", str(limit), "--law", laws.get(name, "learned")], cwd=checkout, capture_output=True, text=True)
            lines = ended.stdout.splitlines()
            row["engines"][name] = json.loads(lines[-1]) if ended.returncode == 0 and lines else [{"r2": 0.0, "slope": math.nan, "why": f"status {ended.returncode}: {' '.join(ended.stderr.splitlines()[-1:])[:300]}"}] * int(knobs["traits"])
    return row


def scored(fit: Mapping) -> bool:
    """Whether the package gave a score before its limit."""
    return "why" not in fit


class Runner:
    """Studies side by side, each in a process and on processors of its own, their lines added to one file."""

    def __init__(self, out: Path, engines: Mapping[str, str], workers: int, threads: int, limit: int, laws: Mapping[str, str] | None = None) -> None:
        self.out, self.engines, self.workers, self.threads, self.limit, self.laws = out, engines, side_by_side.Workers(workers, threads), threads, limit, laws or {}
        self.about, self.given = {name: value for name, value in machine.provenance().items() if name != "commit"} | {"cores": threads}, []
        out.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, knobs: Knobs, seed: int, more: Mapping[str, object], keep: bool = True, others: Mapping[str, list] | None = None) -> None:
        task = json.dumps({"knobs": knobs, "seed": seed, "engines": dict(self.engines), "threads": self.threads, "limit": self.limit, "others": others, "laws": dict(self.laws)})
        row, *_ = self.workers.told("hunt", "one", task)
        self.given.append("status" not in row)
        if "status" in row:
            print("no result:", dict(more), seed, *row["last"][-3:], flush=True)
            return
        if keep:
            side_by_side.add(self.out, dict(more) | row | self.about)
        told = {name: [round(fit["r2"], 3) for fit in row[name]] for name in RIVALS} | {name: ["no end" if not scored(fit) else "failed" if fit["converged"] == "failed" else round(fit["r2"], 3) for fit in fits] for name, fits in row["engines"].items()}
        print(*[f"{name} {value}" for name, value in more.items()], seed, told, f"{sum(fit.get('seconds', 0) for fits in row['engines'].values() for fit in fits):.0f} s", flush=True)

    def warm(self) -> None:
        """Every engine compiles its loops once, so that no fit's time holds that. The other methods stay out of it: their programs may be missing where their scores are stored."""
        self(MIDDLE | {"people": 1_000, "records": 500}, 1, {"first": "to compile"}, keep=False, others={})
        if not self.given.pop():
            raise SystemExit("the first study, which is there to compile the loops, gave no result: its reason stands above")

    def ended(self) -> None:
        """A run that lost every study mustn't look like one that had none to make."""
        if self.given and not any(self.given):
            raise SystemExit(f"none of {len(self.given)} studies gave a result: each one's reason stands above")


def error_of(values: Sequence[float]) -> float | None:
    """The standard error of the mean."""
    return stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("one").add_argument("task", type=json.loads)
    fits = commands.add_parser("engine")
    fits.add_argument("study", type=Path)
    fits.add_argument("--limit", type=int, default=LIMIT)
    fits.add_argument("--law", choices=getattr(drivers, "LAWS", ("learned",)), default="learned")
    arguments = parser.parse_args()
    if arguments.command == "one":
        side_by_side.telling()(one(**arguments.task))
    else:
        engine(arguments.study, arguments.limit, arguments.law)


if __name__ == "__main__":
    main()
