"""``learn_law``'s learner on the genotypes themselves, without the products of all records with each other, so for any number of records.

    python -m benchmarks.averages.learn_on_genotypes COHORT STORE OUT TRAIT... [--starts few wide] [--chains 4] [--inner 10] [--rounds 65/8] [--burn 2] [--kept 8] [--truth] [--columns in_exon] [--bend 0]

COHORT is a folder of ``law_test`` or of ``panel_cohort``, STORE its genotypes. The law, its columns and its learning are ``learn_law``'s (``nodes_of``, ``Update``); OUT/TRAIT.START.npz is a law
for ``law_test test``. OUT/means/TRAIT.START.npz has the ``mean`` of each effect per dosage under it, for every record of the store, and OUT/means/TRAIT.true.npz under the true law. A yes/no trait's are on
the log odds.

The chains are the package's (``piece_chains.PieceChains``), and so are the genotypes, the records' squares beyond the covariates and the pieces, as Stage 0 leaves them: nothing is solved or
searched before. Every start has a law of its own and ``--chains`` chains, and all chains are columns of the same reads. In a round the law is held. The pieces that move are drawn ``--inner`` times over;
the others keep their effects, which stay taken off in every person's residual. Half of a start's chains give one half of the slopes and the rest the other, so that their product has no
sampling error in it. The noise of a start is what its chains leave of the trait on average.

A yes/no trait's effects are on the log odds, with the people's exact likelihood (``sv_pgs.yes_no_terms``), and its noise is 1. All chains of a start write that likelihood about the same log odds: at first
the covariates' alone, and after a twentieth of the rounds, before those whose means are kept, and before the reads that give the means (``Starts.turn``), what they have come to on average.

Then the laws are held at what was learned, and ``--burn`` reads and ``--kept`` more give the effects' means. ``r2`` is with the genetic value of the people outside the fit, beyond the
covariates; with ``--truth`` that under the trait's true law stands beside it, from the same chains, and always that of the effects' means over the last half of the learning rounds, which take no reads
of their own."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import resource
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from benchmarks.averages import learn_law
from benchmarks.averages.same_people import noiseless, r2_of
from benchmarks.compare_commits import beyond, score_beyond
from benchmarks.law_test import commit
from benchmarks.prior_regions import SEED, ZERO_CODE, Problem, Seen, codes_of
from benchmarks.prior_study.arms import replaced
from benchmarks.simulate import CODES_PER_ALLELE
from sv_pgs import stage2_wiring
from sv_pgs import effect_law
from sv_pgs.annotation_design import RARE_VARIANCE
from sv_pgs.binary_likelihood import BernoulliSites
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import DosageStore
from sv_pgs.dual_solve import BlockWork
from sv_pgs.fit_model import DRAW_COUNT
from sv_pgs.full_data_fit import _FullDataMeanField, moment_starts, moments_on_log_odds
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.piece_chains import SUMS, Law, PieceChains, chain_bytes, chains_of
from sv_pgs.piece_sweeps import Part, entering
from sv_pgs.yes_no_terms import Reference, about

NUMBERS = len(effect_law.TRAIT)


def yes_or_no(values: np.ndarray) -> bool:
    return bool(np.isin(values, (0.0, 1.0)).all())


class Engine(NamedTuple):
    """Traits on the package's genotypes. All arrays over records are in the fit's own order of its members."""

    main: Any
    rows: np.ndarray
    """Each record's row in the store."""
    scales: np.ndarray
    """Each record's standard deviation, in codes."""
    left: np.ndarray
    """The share of its variance that the covariates leave. A law's variances are per standard deviation of that, the package's per standard deviation of all of it."""
    people: int
    levels: np.ndarray
    """Of each trait, an effect's expected variance per standard deviation, from Stage 0's moments."""
    noises: np.ndarray
    """Of each trait, the noise by the same moments, 1 for a yes/no one."""
    values: np.ndarray
    """Of each trait, everybody's [traits, people of the fit]."""

    @property
    def unit(self) -> float:
        """What an effect of 1 on the first trait is on its own values, to first order: for a yes/no trait, whose effects are on the log odds, the variance of its zeros and ones."""
        return float(self.values[0].var()) if yes_or_no(self.values[0]) else 1.0

    @property
    def stretches(self) -> list[np.ndarray]:
        """The records of each piece, along the genome."""
        return np.split(self.main.pieces.members, self.main.pieces.bounds[1:-1])


def on_genotypes(problem: Problem, seed: int, work: Callable[[Engine], None], values: np.ndarray | None = None) -> None:
    """``work`` on the package's engine for ``problem`` as Stage 0 leaves it: for its own trait, or for several with these ``values`` [trait][person], all of the same people and covariates.
    Stage 0 takes them together; the ``main`` of the engine is the first one's."""
    values = (problem.values[None] if values is None else values)[:, problem.training].T
    of_one, of_all, ended = stage2_wiring._target_view, [], []

    def seen(statistics: Any, target: int) -> Any:
        of_all.append(statistics)
        return of_one(statistics, target)

    def begun(*, gaussian: Any, statistics: Any, prior: Any, draw_count: int, working_bytes: int, seed: int, **_rest: Any) -> None:
        try:
            moments = moment_starts(of_all[0], np.zeros(of_all[0].ties.member_count), np.repeat(gaussian.training_counts, of_all[0].score.shape[1]))
            if len(moments) != values.shape[1]:
                raise ValueError(f"the covariates explain {values.shape[1] - len(moments)} of the traits")
            main = _FullDataMeanField(gaussian, statistics, prior, draw_count, working_bytes, seed, np.array([moments[0].noise]))
            # Stage 0 has a yes/no trait's zeros and ones, whose moments say how large the effects on the log odds are.
            moments = [moments_on_log_odds(moment, BernoulliSites.start(own)) if yes_or_no(own) else moment for moment, own in zip(moments, values.T, strict=True)]
            people = int(main.training_counts[0])
            work(Engine(
                main, np.asarray(statistics.active_rows, dtype=np.int64), np.asarray(statistics.scales, dtype=np.float64), np.maximum(main.member_squares[:, 0] / people, 1e-9), people,
                np.array([moment.mean_variance for moment in moments]), np.array([moment.noise for moment in moments]), values.T,
            ))
            ended.append(None)
        except Exception as error:  # the package would take an error of arithmetic for a trait without a fit
            ended.append(error)
        raise Seen

    covariates = np.column_stack([np.ones(problem.training.size), problem.covariates[problem.training]])
    with (
        replaced(stage2_wiring, fit_empirical_bayes=begun, learned_shift=lambda **_arguments: 0.0, _target_view=seen),
        tempfile.TemporaryDirectory(prefix="learn_on_genotypes_", ignore_cleanup_errors=True) as place, contextlib.suppress(Seen),
    ):
        stage2_wiring.fit_models(
            store=problem.store, store_columns=problem.training, covariates=covariates, covariate_columns=np.ones((values.shape[1], covariates.shape[1]), dtype=bool), targets=values,
            training=np.ones(values.shape, dtype=bool), trait_types=[TraitType.QUANTITATIVE] * values.shape[1], log_variance_offset=None, budget=detect_compute_budget(), work_dir=Path(place),
            seed=seed, draw_count=DRAW_COUNT, identity={"store": "this call's"}, first=[0],
        )
    if not ended:
        raise RuntimeError("the package refused the trait before its fit began")
    if ended[0] is not None:
        raise ended[0]


def nothing_yet(main: Any, reference: Reference | None = None) -> Part:
    """The trait's model without effects; its chains bring their laws, of as many nodes as this one has. ``reference``: what a yes/no trait's likelihood is written about, for the same ``main``."""
    members, nodes = main.pieces.members.size, 1 + effect_law.SPREAD.size
    none, masks, residuals, factor = np.zeros((members, 1)), main.root.T, main.residual[0][None], main.regressions[0][1]
    if reference is not None:
        masks, residuals, factor = np.sqrt(reference.weights)[None], reference.residuals(main.gaussian.adjusted.own, reference.predictor[None]), reference.factor
    return entering(
        main.pieces, masks=masks, residuals=residuals, columns=main.gaussian.adjusted.columns, factors=[factor], classes=np.zeros(members, dtype=np.int64),
        log_density=np.zeros((1, 1, nodes)), grid=np.zeros((1, 1, nodes)), log_scale=none, squares=main.member_squares[:, :1], mean=none, shift=none,
    )


Gather = Callable[[int, np.ndarray, np.ndarray], None]


def one_read(_source: Any, wanted: list[tuple[PieceChains, np.ndarray, Sequence[int] | None, Gather | None]]) -> BlockWork:
    for chains, noise, pieces, gather in wanted:
        chains.begin(noise, pieces, gather)

    def block(start: int, _stop: int, tile: Any, _shared: dict, _rows: dict) -> None:
        for chains, *_rest in wanted:
            chains.step(start, tile)

    return BlockWork(block=block, answers=lambda: [chains.end() for chains, *_rest in wanted], in_order=True)


def law_bytes(members: int, people: int, chains: int, nodes: int) -> int:
    """The host's bytes of one law that is learned: its ``chains``, each record's chance to act and scale, and the two halves of its effects' means."""
    return chains * chain_bytes(members, people, nodes) + 4 * np.dtype(np.float64).itemsize * members


class Starts:
    """The chains of ``count`` starts, side by side, and all that has an entry for each record: ``learned`` sees numbers, slopes by piece and means, so the same calls can stand for a card.
    What the chains add up at a piece becomes slopes there, so no start holds sums by record."""

    def __init__(self, engine: Engine, columns: np.ndarray, base: np.ndarray, count: int, chains: int, inner: int, seed: int) -> None:
        main, (start, chain) = engine.main, np.divmod(np.arange(count * chains), chains)
        self.engine, self.count, self._each, self._columns, self._base = engine, count, chains, columns, base
        self.noise, self.seconds, self.stretches = np.full(count, engine.noises[0]), 0.0, engine.stretches
        sets, broker = 2 * start + 2 * chain // chains, current_broker()
        if broker is not None:
            broker.reserve(HOST, count * law_bytes(engine.rows.size, engine.people, chains, 1 + effect_law.SPREAD.size), "the laws that are learned").release_with(self)
        self._total, self._visits = np.zeros((count, 2, engine.rows.size)), np.zeros(engine.rows.size)
        self._parts, self._often = effect_law.pieces_of(len(self.stretches)), (inner * np.bincount(sets))[:, None, None]
        self._slopes: dict[int, list[np.ndarray]] = {}
        self._yes_no, alone = yes_or_no(engine.values[0]), None
        if self._yes_no:
            alone = about(engine.values[0], main.gaussian.adjusted.own, np.zeros(engine.people), np.ones(engine.people, dtype=bool))
        # As in ``learn_law.learn``, an eighth of the passes goes before those that count.
        self.moving = PieceChains(
            main.gaussian.source, main.ties.group, main.sign, [main.gaussian.adjusted] * count, [chains_of(nothing_yet(main, alone), count * chains)], names=np.column_stack([start, chain]),
            sets=sets, passes=inner, before=inner // 8, numbers=NUMBERS, seed=seed, yes_no=None if alone is None else dict.fromkeys(range(count), alone),
        )

    def turn(self) -> None:
        """The likelihood of a yes/no trait is written anew, about the mean log odds of each start's chains as they stand. That of a measured trait is the same about any."""
        began, main = time.perf_counter(), self.engine.main
        for start in range(self.count if self._yes_no else 0):
            score = self.moving.predictors(start).mean(axis=0)
            self.moving.write_about(start, about(self.engine.values[0], main.gaussian.adjusted.own, score, np.ones(score.size, dtype=bool)))
        self.seconds += time.perf_counter() - began

    def hold(self, laws: list[effect_law.Nodes]) -> None:
        """Each start's chains draw from its law from now on."""
        for start, law in enumerate(laws):
            self.moving.laws[start] = Law(
                law.log_weight[None], law.log_variance[None], law.log_scale - np.log(self.engine.left), acting=law.acting, acts=law.acts, rates=law.rates, stretches=law.stretches,
            )

    def hold_at(self, numbers: list[np.ndarray]) -> None:
        """``hold`` at the laws of these numbers."""
        self.hold([effect_law.nodes_of(own, self._columns, self._base) for own in numbers])

    def rounds(self, share: int) -> list[range]:
        """The pieces in ``share`` sets, or as many as there are pieces, for rounds in which only one of them moves."""
        return self.moving.rounds(share)

    def read(self, pieces: Sequence[int] | None = None, keep: bool = False) -> None:
        """The ``pieces`` move, and ``slopes`` has theirs; or all do, for their effects alone. Then each start's noise is what its chains leave, for a yes/no trait 1 as before.
        ``keep``: the effects' means in this read count for ``means``."""
        self._slopes = {}
        began, main = time.perf_counter(), self.engine.main
        residuals = main.gaussian.source.together(one_read, (self.moving, np.repeat(self.noise, self._each), pieces, partial(self._gather, pieces is not None, keep)))
        if not self._yes_no:
            self.noise = np.square(residuals).sum(axis=1).reshape(self.count, self._each).mean(axis=1) / main.residual_dimension[0]
        self.seconds += time.perf_counter() - began

    def _gather(self, slopes: bool, keep: bool, piece: int, rows: np.ndarray, sums: np.ndarray) -> None:
        """What the starts keep of a piece's ``sums`` over this read [sets, laws, records of the piece]."""
        found = (sums / self._often).reshape(self.count, 2, *sums.shape[1:])
        if keep:
            self._total[:, :, rows] += found[:, :, SUMS.index("mean")]
            self._visits[rows] += 1.0
        if slopes:
            own = found[:, :, len(SUMS) :]
            own[:, :, 0] -= np.stack([self.moving.laws[start].acting[rows] for start in range(self.count)])[:, None]
            self._slopes[piece] = [effect_law.slopes_of(one, self._columns[rows], self._parts) for one in own]

    def slopes(self, moved: Sequence[int], parts: int) -> list[list[np.ndarray]]:
        """Of each start, what ``effect_law.Update.take`` wants of the pieces that ``moved`` in the last read: [halves, ``parts``, numbers] from each."""
        if parts != self._parts:
            raise ValueError(f"the slopes were added up in {self._parts} parts a piece, not {parts}")
        return [[self._slopes[piece][start] for piece in moved] for start in range(self.count)]

    def means(self) -> np.ndarray:
        """The effects' means over the reads that were kept since the last call, per standard deviation [starts, halves, records]. Every record needs one."""
        found = self._total / self._visits
        self._total[:], self._visits[:] = 0.0, 0.0
        return found


def learned(starts: Starts, names: list[str], levels: Sequence[float], columns: int, rounds: int, share: int, seed: int) -> tuple[list[dict], np.ndarray]:
    """What ``learn_law.learn`` gives of each law, and the effects' means over the last half of the rounds. Each law begins at a start of ``learn_law``, one of the ``names``, with the expected
    variance of an effect in ``levels``, and has numbers for that many ``columns``. The ``starts`` may be on a card (``card_law.CardStarts``)."""
    began, ways, sets = time.perf_counter(), [[] for _name in names], starts.rounds(share)
    updates = [effect_law.Update(name, level, columns, len(starts.stretches), rounds, seed) for name, level in zip(names, levels, strict=True)]
    with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        for turn in range(rounds):
            if turn in (rounds // 20, rounds - rounds // 2):
                starts.turn()
            starts.hold_at([update.numbers for update in updates])
            if turn == 0:
                starts.read()  # the way from no effects to those of the first laws
            moved = range(len(starts.stretches)) if turn == 0 else sets[turn % len(sets)]
            starts.read(moved, keep=turn >= rounds - rounds // 2)
            gains = list(pool.map(lambda update, slopes: update.take(moved, slopes), updates, starts.slopes(moved, updates[0].pieces)))
            if turn % max(rounds // 6, 1) == 0 or turn == rounds - 1:
                for update, gain, noise, way in zip(updates, gains, starts.noise, ways, strict=True):
                    way.append({"round": turn, "promised": round(gain, 2), "noise": round(float(noise), 5), "numbers": np.round(update.numbers[:NUMBERS], 2).tolist()})
                print("ROUND", json.dumps({
                    "round": turn, "seconds": round(time.perf_counter() - began, 1), "reading": round(starts.seconds, 1), "promised at most": round(max(gains), 2), "peak_gb": peak(),
                }), flush=True)
        found = list(pool.map(effect_law.Update.found, updates))
    seconds = round(time.perf_counter() - began, 1)
    return [{**own, "way": way, "seconds": seconds} for own, way in zip(found, ways)], starts.means()


def averaged(starts: Starts, burn: int, kept: int) -> np.ndarray:
    """The effects' means under the laws that the starts hold, as ``Starts.means`` gives them."""
    starts.turn()
    for read in range(burn + kept):
        starts.read(keep=read >= burn)
    return starts.means()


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
        np.zeros((NUMBERS, 2)), np.zeros((NUMBERS, 2)),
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


def judged(problem: Problem, engine: Engine, means: np.ndarray) -> list[dict[str, float]]:
    """Of each start's halves [starts, halves, records]: the r2 of their mean, and that of endlessly many such chains."""
    starts, halves, _records = means.shape
    effects, order = (means / engine.scales).reshape(starts * halves, -1).astype(np.float32), np.argsort(engine.rows)
    scores = np.zeros((len(effects), problem.test.size))
    for part, codes in codes_of(problem.store, engine.rows[order], problem.test):
        scores += effects[:, order[part]] @ (codes.astype(np.float32) - np.float32(ZERO_CODE))
    covariates = problem.covariates[problem.test]
    truth = beyond(covariates, problem.genetic[problem.test])
    of_starts = np.stack([score_beyond(covariates, score) for score in scores]).reshape(starts, halves, -1)
    return [{"r2": round(r2_of(own, truth), 5), "endless": round(noiseless(own, truth), 5)} for own in of_starts]


def columns_of(problem: Problem, engine: Engine, more: list[str], bend: float) -> tuple[list[str], np.ndarray, np.ndarray]:
    """``learn_law.columns_of`` over the records of the fit; ``more``: annotations beside those that the cohort names."""
    names = [*problem.records.get("annotation_names", np.array([], dtype=str)).tolist(), *more]
    own = {name: problem.records[name][engine.rows] for name in ("kind", "sv_length", *names)}
    return learn_law.columns_of(own | {"annotation_names": np.array(names, dtype=str)}, np.square(engine.scales / CODES_PER_ALLELE), bend)


def write(path: Path, engine: Engine, records: int, found: dict, names: list[str], columns: np.ndarray, base: np.ndarray, label: str, r2: float) -> None:
    """``learn_law.write`` over every record of the store, for effects on the trait's own values; one that is not in the fit has no effect."""
    whole, scale, diagonal = np.zeros((records, columns.shape[1])), np.zeros(records), np.zeros(records)
    whole[engine.rows], scale[engine.rows], diagonal[engine.rows] = columns, base + 2.0 * np.log(engine.unit), engine.left * engine.people * np.square(engine.scales)
    learn_law.write(path, found, names, whole, scale, engine.people, diagonal, label, r2)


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
    parser.add_argument("--starts", nargs="+", default=["few", "wide"])
    parser.add_argument("--rounds", type=learn_law.schedule, default=(65, 8), help="ROUNDS, or ROUNDS/SHARE")
    for name, number in (("chains", 4), ("inner", 10), ("burn", 2), ("kept", 8), ("seed", 11)):
        parser.add_argument(f"--{name}", type=int, default=number)
    parser.add_argument("--truth", action="store_true")
    parser.add_argument("--columns", nargs="*", default=[])
    parser.add_argument("--bend", type=float, default=RARE_VARIANCE, help="``learn_law``'s")
    given = parser.parse_args(arguments)
    if given.chains < 2:
        parser.error("a start needs two chains at least, one for each half of its slopes")
    if given.rounds[0] // 2 < given.rounds[1]:
        parser.error("the last half of the rounds has to move every piece")
    given.out.mkdir(parents=True, exist_ok=True)
    for trait in given.traits:
        began = time.perf_counter()
        with opened(given.cohort, given.store, trait) as problem:

            def work(engine: Engine) -> None:
                ready, (names, columns, base) = time.perf_counter() - began, columns_of(problem, engine, given.columns, given.bend)
                print("READY", trait, json.dumps({
                    "commit": commit(), "records": engine.rows.size, "people": engine.people, "outside": problem.test.size, "pieces": len(engine.stretches), "columns": names,
                    "processors": len(os.sched_getaffinity(0)), "seconds": round(ready, 1), "peak_gb": peak(),
                }), flush=True)
                starts = Starts(engine, columns, base, len(given.starts), given.chains, given.inner, given.seed)
                found, late = learned(starts, given.starts, [engine.levels[0]] * starts.count, columns.shape[1], *given.rounds, given.seed)
                here = time.perf_counter()
                starts.hold_at([one["numbers"] for one in found])
                held = averaged(starts, given.burn, given.kept)
                averaging = time.perf_counter() - here
                own, records = judged(problem, engine, np.concatenate([held, late])), problem.records["kind"].size
                slope = float(np.load(given.cohort / "traits.npz").get(f"slope_{trait}", 1.0))
                law = true_law(given.cohort / "laws" / f"{trait}.true.npz", engine, slope) if given.truth else None
                truth = [None] * starts.count
                if law is not None:
                    starts.hold([law] * starts.count)
                    exact = averaged(starts, given.burn, given.kept)
                    truth = judged(problem, engine, exact)
                    write_means(given.out / "means" / f"{trait}.true.npz", engine, records, exact)
                for name, one, reached, last, best, means in zip(given.starts, found, own[: starts.count], own[starts.count :], truth, held, strict=True):
                    write_means(given.out / "means" / f"{trait}.{name}.npz", engine, records, means)
                    write(given.out / f"{trait}.{name}.npz", engine, records, one, names, columns, base, f"samples on the genotypes, start {name}", reached["r2"])
                    print("LEARNED", trait, name, json.dumps({
                        "rounds": given.rounds[0], "share": given.rounds[1], "chains": given.chains, "inner": given.inner, **reached, "from the last rounds": last, "with the true law": best,
                        "seconds": {"before": round(ready, 1), "learning": one["seconds"], "means": round(averaging, 1)}, "peak_gb": peak(), **learn_law.told(one, names), "way": one["way"],
                    }), flush=True)

            on_genotypes(problem, SEED, work)


if __name__ == "__main__":
    main()
