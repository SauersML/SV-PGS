"""``learn_law``'s learner on the genotypes themselves, without the products of all records with each other, so for any number of records.

    python -m benchmarks.averages.learn_on_genotypes COHORT STORE OUT TRAIT... [--starts few many] [--chains 4] [--inner 10] [--rounds 65/8] [--first 96/65] [--burn 2] [--kept 8] [--truth] [--columns in_exon]

COHORT is a folder of ``law_test`` or of ``panel_cohort``, STORE its genotypes. The learning is the package's (``sv_pgs.law_learning``), from ``--chains`` chains a start, which a round draws ``--inner``
times over. It begins on ``--first`` pieces of the genome, or on all where that is more than half of them, and gets
as many rounds as stand behind the stroke with each further part. With several ``--first`` a trait is learned once from each, on the same genotypes, and each has its folder ``first-N-ROUNDS`` in OUT. The law's columns are ``learn_law``'s; OUT/TRAIT.START.npz is a law for ``law_test test``. OUT/means/TRAIT.START.npz has the ``mean`` of each effect per
dosage under it, for every record of the store, and OUT/means/TRAIT.true.npz under the true law. A yes/no trait's are on the log odds.

Then the laws are held at what was learned, and ``--burn`` reads and ``--kept`` more give the effects' means. ``r2`` is with the genetic value of the people outside the fit, beyond the
covariates; with ``--truth`` that under the trait's true law stands beside it, from the same chains, and always that of the effects' means over the last half of the learning rounds, which take no reads
of their own."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import resource
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from benchmarks import fitting
from benchmarks.averages import learn_law
from benchmarks.averages.same_people import noiseless, r2_of
from benchmarks.judge import beyond, score_beyond
from benchmarks.law_test import commit
from benchmarks.prior_regions import SEED, ZERO_CODE, Problem, Seen, codes_of
from benchmarks.prior_study.arms import replaced
from benchmarks.simulate import CODES_PER_ALLELE
from sv_pgs import effect_law, law_learning, stage2_wiring
from sv_pgs.annotation_design import LawColumns
from sv_pgs.binary_likelihood import BernoulliSites
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import DosageStore
from sv_pgs.dual_solve import DualGaussian
from sv_pgs.trait_data import MomentStart, Trait, moment_starts, moments_on_log_odds


def beginning(text: str) -> tuple[int, int]:
    """``--first``: how many pieces a law begins on, and how many rounds it gets with each further part."""
    first, _, later = text.partition("/")
    return int(first), int(later or law_learning.LATER)


def yes_or_no(values: np.ndarray) -> bool:
    return bool(np.isin(values, (0.0, 1.0)).all())


class Engine(NamedTuple):
    """Traits on the package's genotypes. All arrays over records are in the fit's own order of its members."""

    trait: Trait
    """The first one."""
    rows: np.ndarray
    """Each record's row in the store."""
    scales: np.ndarray
    """Each record's standard deviation, in codes."""
    left: np.ndarray
    """The share of its variance that the covariates leave. A law's variances are per standard deviation of that, the package's per standard deviation of all of it."""
    people: int
    moments: list[MomentStart]
    """Of each trait, what Stage 0 says; for a yes/no one on the log odds."""
    values: np.ndarray
    """Of each trait, everybody's [traits, people of the fit]."""
    trait_of: Callable[[int, Any], Trait]
    """One of the traits, by its number, with its genotypes from a source: the first one's, or a seat there (``side_by_side``)."""

    @property
    def levels(self) -> np.ndarray:
        """Of each trait, an effect's expected variance per standard deviation."""
        return np.array([moment.mean_variance for moment in self.moments])

    @property
    def noises(self) -> np.ndarray:
        """Of each trait, 1 for a yes/no one."""
        return np.array([moment.noise for moment in self.moments])

    @property
    def unit(self) -> float:
        """What an effect of 1 on the first trait is on its own values, to first order: for a yes/no trait, whose effects are on the log odds, the variance of its zeros and ones."""
        return float(self.values[0].var()) if yes_or_no(self.values[0]) else 1.0

    @property
    def stretches(self) -> list[np.ndarray]:
        """The records of each piece, along the genome."""
        return np.split(self.trait.pieces.members, self.trait.pieces.bounds[1:-1])


def on_genotypes(problem: Problem, seed: int, work: Callable[[Engine], None], values: np.ndarray | None = None, on_card: bool = False) -> None:
    """``work`` on the package's engine for ``problem`` as Stage 0 leaves it: for its own trait, or for several with these ``values`` [trait][person], all of the same people and covariates.
    Stage 0 takes them together. ``on_card``: the genotypes go to the machine's card, where the package itself would sample a measured trait on the
    processors."""
    values = (problem.values[None] if values is None else values)[:, problem.training].T
    of_one, of_all, ended = stage2_wiring._target_view, [], []

    def seen(statistics: Any, target: int) -> Any:
        of_all.append(statistics)
        return of_one(statistics, target)

    def begun(gaussian: Any, statistics: Any, *_records: Any, **_rest: Any) -> None:
        try:
            moments = moment_starts(of_all[0], np.zeros(of_all[0].ties.member_count), np.repeat(gaussian.training_counts, of_all[0].score.shape[1]))
            if len(moments) != values.shape[1]:
                raise ValueError(f"the covariates explain {values.shape[1] - len(moments)} of the traits")
            # Stage 0 has a yes/no trait's zeros and ones, whose moments say how large the effects on the log odds are.
            moments = [moments_on_log_odds(moment, BernoulliSites.start(own)) if yes_or_no(own) else moment for moment, own in zip(moments, values.T, strict=True)]

            def made(number: int, own: DualGaussian) -> Trait:
                return Trait.of(own, statistics, moments[number], labels=values[:, number] if yes_or_no(values[:, number]) else None)

            def trait_of(number: int, source: Any) -> Trait:
                return made(number, DualGaussian(source=source, training=gaussian.training, targets=values[:, [number]], covariates=gaussian.adjusted))

            trait = made(0, gaussian)
            work(Engine(
                trait, np.asarray(statistics.active_rows, dtype=np.int64), np.asarray(statistics.scales, dtype=np.float64), np.maximum(trait.squares / trait.people, 1e-9), trait.people,
                moments, values.T, trait_of,
            ))
            ended.append(None)
        except Exception as error:  # the package would take an error of arithmetic for a trait without a fit
            ended.append(error)
        raise Seen

    covariates = np.column_stack([np.ones(problem.training.size), problem.covariates[problem.training]])
    where = {"_device": lambda budget, _trait_type: budget} if on_card else {}
    with (
        replaced(stage2_wiring, fit_from_samples=begun, _target_view=seen, **where), contextlib.suppress(Seen),
    ):
        fitting.inside(
            problem.store, problem.training, covariates, values, seed=seed,
            trait_types=[TraitType.QUANTITATIVE] * values.shape[1], identity={"store": "this call's"}, first=[0],
        )
    if not ended:
        raise RuntimeError("the package refused the trait before its fit began")
    if ended[0] is not None:
        raise ended[0]


def true_law(file: Path, engine: Engine, slope: float) -> effect_law.Nodes | None:
    """``law_test``'s true law, per standard deviation; None for one of more parts than acting or not. ``slope``: what an effect of 1 on the liability is on the trait's own values."""
    kept, rows = np.load(file), engine.rows
    if kept["share"].shape[1] != 2:
        return None
    unit = (slope if "unit" in kept and str(kept["unit"]) == "liability" else 1.0) / engine.unit
    variance = kept["scale"][rows] * kept["variance"][1] * np.square(unit * engine.scales / CODES_PER_ALLELE) * engine.left
    # A record that doesn't act keeps e^-16 of the variance that it has if it does, as in ``learn_law.true_law``.
    return effect_law.Nodes(
        np.clip(kept["share"][kept["kind"][rows], 1], 1e-12, 1.0 - 1e-12), np.log(np.maximum(variance, 1e-30)), np.array([False, True]), np.zeros(2), np.array([-16.0, 0.0]),
        np.zeros((law_learning.NUMBERS, 2)), np.zeros((law_learning.NUMBERS, 2)),
    )


def peak() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9, 1)


@contextlib.contextmanager
def opened(cohort: Path, store: Path, name: str) -> Iterator[Problem]:
    people, traits, records = np.load(cohort / "people.npz"), np.load(cohort / "traits.npz"), dict(np.load(cohort / "records.npz"))
    genetic = traits[f"genetic_{name}" if f"genetic_{name}" in traits else "genetic"]
    with DosageStore.open(store) as held:
        yield Problem(
            store=held, training=np.flatnonzero(people["training"]), test=np.flatnonzero(~people["training"]), covariates=people["covariates"], values=traits[name], genetic=genetic, records=records, trait=None, scale=None,
        )


def scores_of(problem: Problem, engine: Engine, means: np.ndarray) -> np.ndarray:
    """The scores of the people outside the fit beyond the covariates, by each start's halves [starts, halves, people], with these ``means`` [starts, halves, records]."""
    starts, halves, _records = means.shape
    effects, order = (means / engine.scales).reshape(starts * halves, -1).astype(np.float32), np.argsort(engine.rows)
    scores = np.zeros((len(effects), problem.test.size))
    for part, codes in codes_of(problem.store, engine.rows[order], problem.test):
        scores += effects[:, order[part]] @ (codes.astype(np.float32) - np.float32(ZERO_CODE))
    return np.stack([score_beyond(problem.covariates[problem.test], score) for score in scores]).reshape(starts, halves, -1)


def judged(problem: Problem, engine: Engine, means: np.ndarray) -> list[dict[str, float]]:
    """Of each start's halves [starts, halves, records]: the r2 of their mean, and that of endlessly many such chains, neither of them a number in a trait that nothing explains; and the variance of the
    score of their mean over the trait's own, which is the damage there."""
    covariates, of_starts = problem.covariates[problem.test], scores_of(problem, engine, means)
    truth = beyond(covariates, problem.genetic[problem.test])
    whole = float(np.square(beyond(covariates, problem.values[problem.test])).sum())
    varies = [float(np.square(engine.unit * own.mean(axis=0)).sum()) / whole for own in of_starts]
    with np.errstate(invalid="ignore"):
        return [{"r2": round(r2_of(own, truth), 5), "endless": round(noiseless(own, truth), 5), "varies": round(least, 6)} for own, least in zip(of_starts, varies, strict=True)]


def columns_of(problem: Problem, engine: Engine, more: list[str]) -> tuple[LawColumns, effect_law.OwnColumns, np.ndarray]:
    """``learn_law.columns_of`` over the records of the fit, the scale per standard deviation that the covariates leave; ``more``: annotations beside those that the cohort names."""
    names = [*problem.records.get("annotation_names", np.array([], dtype=str)).tolist(), *more]
    own = {name: problem.records[name][engine.rows] for name in ("kind", "sv_length", *names)}
    design, columns, scale = learn_law.columns_of(own | {"annotation_names": np.array(names, dtype=str)}, np.square(engine.scales / CODES_PER_ALLELE), engine.people)
    return design, columns, scale + np.log(engine.left)


def begun(by_round: np.ndarray, parts: list[tuple[int, int]], names: Sequence[str]) -> dict[str, float]:
    """The numbers of the law that the rounds with the whole genome begin with, of all ``by_round``: what a part of it has said before."""
    numbers = by_round[sum(rounds for _pieces, rounds in parts[:-1])]
    return dict(zip([*effect_law.TRAIT, *(f"{name}, {what}" for what in ("odds", "variance") for name in names)], np.round(numbers, 2).tolist(), strict=True))


def write(path: Path, engine: Engine, records: int, found: dict, design: LawColumns, columns: effect_law.OwnColumns, base: np.ndarray, label: str, r2: float) -> None:
    """``learn_law.write`` over every record of the store, for effects on the trait's own values; one that is not in the fit has no effect."""
    whole, scale, diagonal = np.zeros((records, columns.shape[1])), np.zeros(records), np.zeros(records)
    whole[engine.rows], scale[engine.rows], diagonal[engine.rows] = columns[:], base + 2.0 * np.log(engine.unit), engine.left * engine.people * np.square(engine.scales)
    learn_law.write(path, found, design, whole, scale, engine.people, diagonal, label, r2)


def write_means(path: Path, engine: Engine, records: int, means: np.ndarray) -> None:
    """The effects' ``means`` [..., records of the fit], averaged, per dosage and over every record of the store; one that is not in the fit has no effect."""
    whole = np.zeros(records)
    whole[engine.rows] = means.reshape(-1, engine.rows.size).mean(axis=0) / engine.scales * CODES_PER_ALLELE
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mean=whole)


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("traits", nargs="+")
    parser.add_argument("--starts", nargs="+", default=law_learning.STARTS)
    parser.add_argument("--rounds", type=learn_law.schedule, default=(law_learning.ROUNDS, law_learning.SHARE), help="ROUNDS, or ROUNDS/SHARE")
    for name, number in (("chains", law_learning.CHAINS), ("inner", law_learning.PASSES), ("burn", 2), ("kept", 8), ("seed", 11)):
        parser.add_argument(f"--{name}", type=int, default=number)
    parser.add_argument("--first", type=beginning, nargs="+", default=[(law_learning.FIRST, law_learning.LATER)], help="PIECES, or PIECES/ROUNDS")
    parser.add_argument("--truth", action="store_true")
    parser.add_argument("--columns", nargs="*", default=[])
    given = parser.parse_args(arguments)
    if len(given.starts) < 2 or given.chains < law_learning.CHAINS:
        parser.error(f"whether a trait has settled takes two starts of {law_learning.CHAINS} chains at least")
    if given.rounds[0] // 2 < given.rounds[1]:
        parser.error("the last half of the rounds has to move every piece")
    given.out.mkdir(parents=True, exist_ok=True)
    for trait in given.traits:
        began = time.perf_counter()
        with opened(given.cohort, given.store, trait) as problem:

            def work(engine: Engine) -> None:
                ready, (design, columns, base) = time.perf_counter() - began, columns_of(problem, engine, given.columns)
                print("READY", trait, json.dumps({
                    "commit": commit(), "records": engine.rows.size, "people": engine.people, "outside": problem.test.size, "pieces": len(engine.stretches), "columns": design.names,
                    "processors": len(os.sched_getaffinity(0)), "seconds": round(ready, 1), "peak_gb": peak(),
                }), flush=True)

                def learned(first: int, later: int, out: Path) -> None:
                    rounds, share = given.rounds
                    found, late, _noise, starts, settled = law_learning.learn(
                        engine.trait, columns, base, given.starts, seed=given.seed, rounds=rounds, share=share, chains=given.chains, passes=given.inner, first=first, later=later,
                    )
                    print("SETTLED", trait, json.dumps({"first": first, "later": later, **settled._asdict()}), flush=True)
                    here = time.perf_counter()
                    starts.hold_at([one["numbers"] for one in found])
                    held = law_learning.averaged(starts, given.burn, given.kept)
                    averaging = time.perf_counter() - here
                    own, records = judged(problem, engine, np.concatenate([held, late])), problem.records["kind"].size
                    slope = float(np.load(given.cohort / "traits.npz").get(f"slope_{trait}", 1.0))
                    law = true_law(given.cohort / "laws" / f"{trait}.true.npz", engine, slope) if given.truth else None
                    truth = [None] * starts.count
                    if law is not None:
                        starts.hold([law] * starts.count)
                        exact = law_learning.averaged(starts, given.burn, given.kept)
                        truth = judged(problem, engine, exact)
                        write_means(out / "means" / f"{trait}.true.npz", engine, records, exact)
                    for name, one, reached, last, best, means in zip(given.starts, found, own[: starts.count], own[starts.count :], truth, held, strict=True):
                        write_means(out / "means" / f"{trait}.{name}.npz", engine, records, means)
                        write(out / f"{trait}.{name}.npz", engine, records, one, design, columns, base, f"samples on the genotypes, start {name}", reached["r2"])
                        print("LEARNED", trait, name, json.dumps({
                            "first": first, "later": later, "rounds": one["rounds"], "share": share, "chains": given.chains, "inner": given.inner, **reached, "from the last rounds": last, "with the true law": best,
                            "seconds": {"before": round(ready, 1), "learning": one["seconds"], "means": round(averaging, 1)}, "peak_gb": peak(), **learn_law.told(one, design.names), "parts": one["parts"], "begun": begun(one["by_round"], one["parts"], design.names), "near": one["near"], "away": one["away"], "drops": one["drops"],
                            "way": [{"round": at["round"], "promised": round(at["promised"], 2), "noise": round(at["noise"], 5), "farthest": at["farthest"], "numbers": np.round(at["numbers"], 2).tolist()} for at in one["way"]],
                        }), flush=True)

                for first, later in given.first:
                    learned(first, later, given.out if len(given.first) == 1 else given.out / f"first-{first}-{later}")

            on_genotypes(problem, SEED, work)


if __name__ == "__main__":
    main()
