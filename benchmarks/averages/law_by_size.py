"""How much r2 does it cost to learn the effects' law from the trait itself, by the number of records it is learned from?

    python -m benchmarks.law_test cohort SOURCE COHORT --kinds sparse dense --draws 10 20
    python -m benchmarks.law_test products COHORT
    python -m benchmarks.averages.law_by_size COHORT OUT.tsv KIND... [--minutes M]
    python -m benchmarks.averages.law_by_size COHORT OUT.tsv whole_dense5 --sizes 1x1 1x10 1x82    a genome's 82 stretches
    python -m benchmarks.averages.law_by_size COHORT DRAWN.tsv KIND --saved OUT.KIND.npz --laws 6    the same laws again, not each at its posterior's mean but as draws from it

All draws of a kind that the cohort has are sampled under laws learned from a tenth of the records, a third, all, and from the records of 3 and of 10 draws together, which say as much about a law as one trait
that is so many times as long. A part's law is used in its own part alone, beside the laws of the other parts. So every size is judged by the same whole trait: r2 of the effects' posterior means with the
true genetic value of the people outside the fit, less that under the true law. ``nothing`` is the middle of the learner's prior with the trait's own level. A tenth of the records of ten draws is as much as all
records of one, by the other way to count: the two must agree, or draws together don't stand for length.

Beside it stands the r2 of all draws taken as the stretches of one genome (OUT.genome.tsv): their scores and genetic values added up, as over people who have every stretch on its own. A genome has one
level, so ``nothing, one level`` has the mean of the draws'.

The learner is ``learn_law``'s, ``Update``. Only the sampling is written anew: all sizes, draws and chains move side by side, so that one read of the table of products serves every one of them.

A yes/no trait's likelihood is written about its effects, as in ``learn_law.learn``: after a twentieth and after half of the rounds it is read again about their means since it was last, averaged over all
chains of the draw. So every law of a draw is judged with the same likelihood, and the true law too. A measured trait's is the same about every place."""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import os
import resource
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks.averages.learn_law import SIDE_BY_SIDE, Law, Products, columns_of, each, spread_of, told, true_law
from benchmarks.averages.yes_no import YesNo
from benchmarks.judge import score_beyond
from benchmarks.machine import processor
from benchmarks.law_test import Trait, commit
from sv_pgs.effect_law import Update, slopes_of

SIZES = ((10, 1), (3, 1), (1, 1), (1, 3), (1, 10), (10, 10))
"""Into how many parts the records are cut for a law of their own, and how many draws share one."""
GIVEN = ("true", "nothing", "nothing, one level")
"""The laws that every draw is judged under beside the learned ones."""
DRAWN = 12
"""Laws from each posterior that are saved."""
BLOCK = 250
"""Records whose products with all effects one processor calculates at a time."""
COLUMNS = ("kind", "draw", "cases", "people", "learned_from", "parts", "together", "r2", "true_r2", "lost", "true_lost", "first_chain", "second_chain", "numbers", "seconds", "peak_gb", "cores", "processor", "commit", "laws")


@dataclass
class Learner:
    """One law: the draws and the stretches that it is learned from and used in."""

    parts: int
    together: int
    draws: Sequence[int]
    stretches: range
    chains: list[int]
    update: Update

    @property
    def members(self) -> list[tuple[int, int]]:
        return list(product(self.chains, self.stretches))


class Laws:
    """Every chain's law, whose width may differ between stretches."""

    def __init__(self, chains: int, products: Products) -> None:
        self.stretches, records = products.stretches, len(products.gram)
        self.chance, self.middle, self.small, self.width = np.empty((chains, records)), np.empty((chains, records)), np.empty((chains, records)), np.empty((chains, len(products.stretches)))

    def put(self, chains: Sequence[int], stretches: range, law: Law, rows: slice) -> None:
        for chain in chains:
            self.chance[chain, rows], self.middle[chain, rows], self.width[chain, stretches.start : stretches.stop], self.small[chain, rows] = law


def rows_of(products: Products, stretches: range) -> slice:
    return slice(int(products.stretches[stretches.start][0]), int(products.stretches[stretches.stop - 1][-1]) + 1)


def swept(products: list[Products], deviations: list[np.ndarray], laws: Laws, effects: np.ndarray, explained: np.ndarray, burn: int, sweeps: int, seed: int, pool: ThreadPoolExecutor,
          columns: np.ndarray | None = None, pieces: np.ndarray | None = None) -> tuple[dict[tuple[int, int], np.ndarray], np.ndarray]:
    """``learn_law.swept`` for many chains, each with its own trait and law: the slopes by chain and stretch, if ``pieces`` says into how many each is cut, and the effects' means."""
    gram, stretches = products[0].gram, products[0].stretches
    noises, means, reach, slopes = [own.noise(said) for own, said in zip(products, explained, strict=True)], np.zeros_like(effects), np.empty(effects.shape[::-1], np.float32), {}

    def one(task: tuple[int, int]) -> None:
        chain, at = task
        rows, own = stretches[at], products[chain]
        here, noise, to_code = slice(rows[0], rows[-1] + 1), noises[chain], deviations[chain][rows[0] : rows[-1] + 1]
        mine = effects[chain, here].copy()
        pull = (own.scores[here] - reach[here, chain] + blocks[at] @ mine.astype(np.float32)) / noise
        law = laws.chance[chain, here], laws.middle[chain, here] + to_code, float(laws.width[chain, at]), laws.small[chain, here] + to_code
        found, field, means[chain, here] = own.step(at, blocks[at], pull, noise, own.prior(at, *law), mine, burn + sweeps, burn, seed + 1000 * chain + at)
        effects[chain, here] = mine
        explained[chain, at] = mine @ (own.scores[here] + noise * field)
        if pieces is not None:
            slopes[task] = slopes_of(found, columns[here], int(pieces[chain, at]))

    for turn in range(SIDE_BY_SIDE):
        group, held = range(turn, len(stretches), SIDE_BY_SIDE), effects.astype(np.float32).T

        def reached(rows: np.ndarray) -> None:
            reach[rows[0] : rows[-1] + 1] = gram[rows[0] : rows[-1] + 1] @ held

        blocks = dict(zip(group, pool.map(lambda at: np.ascontiguousarray(gram[stretches[at][0] : stretches[at][-1] + 1, stretches[at][0] : stretches[at][-1] + 1]), group)))
        list(pool.map(reached, [stretches[at][first : first + BLOCK] for at in group for first in range(0, len(stretches[at]), BLOCK)]))
        # All chains of a stretch one after the other: they share its products, which fit into a processor's cache; those of all stretches don't, and then every chain waits for the memory.
        list(pool.map(one, ((chain, at) for at in group for chain in range(len(products)))))
    return slopes, means


def learners_of(products: list[Products], columns: int, rounds: int, seed: int, pool: ThreadPoolExecutor, sizes: Sequence[tuple[int, int]]) -> tuple[list[Learner], list[int]]:
    """The learners of all ``sizes``, and the draw of every chain. A size with more draws together than there are is left out, and so are the draws that don't fill a group."""
    chain_draws, wanted = [], []
    for parts, together in sizes:
        cuts = [range(int(cut[0]), int(cut[-1]) + 1) for cut in np.array_split(np.arange(len(products[0].stretches)), parts) if cut.size]
        for first in range(0, len(products) - together + 1, together):
            draws = range(first, first + together)
            chains = list(range(len(chain_draws), len(chain_draws) + together))
            chain_draws += draws
            wanted += [(parts, together, draws, cut, chains) for cut in cuts]
    places = sorted({(draw, cut) for _parts, _together, draws, cut, _chains in wanted for draw in draws}, key=str)
    levels = dict(zip(places, pool.map(lambda place: replace(products[place[0]], stretches=products[0].stretches[place[1].start : place[1].stop], pairs=[]).level(), places)))
    return [Learner(*own[:5], Update("few", float(np.mean([levels[draw, own[3]] for draw in own[2]])), columns, len(own[4]) * len(own[3]), rounds, seed)) for own in wanted], chain_draws


def moments(trait: Trait, score: np.ndarray) -> np.ndarray:
    """The covariance of a score with the true genetic value, both beyond the covariates, and the variances of these two."""
    both = np.cov(score_beyond(trait.covariates, score), trait.truth)
    return np.array([both[0, 1], both[0, 0], both[1, 1]])


def as_one(moments: np.ndarray) -> np.ndarray:
    """The r2 from sums of ``moments``, below 0 for a score that points the wrong way."""
    return moments[..., 0] * np.abs(moments[..., 0]) / (moments[..., 1] * moments[..., 2])


def parts_and_draws(text: str) -> tuple[int, int]:
    parts, together = text.split("x")
    return int(parts), int(together)


def moved(update: Update, slopes: list[np.ndarray]) -> Update:
    update.take(range(len(slopes)), slopes)
    return update


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cohort", type=Path)
    parser.add_argument("out", type=Path, help="a table with a row for each draw and size; the laws go beside it")
    parser.add_argument("kinds", nargs="+", help="of ``law_test``'s traits: all draws that the cohort has")
    parser.add_argument("--sizes", type=parts_and_draws, nargs="+", default=SIZES, metavar="PARTSxDRAWS", help="into how many parts the records are cut for a law, and how many draws share one")
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--sweeps", type=int, default=40)
    parser.add_argument("--last", type=int, default=120, help="rounds of ten sweeps for the means, for each of two chains")
    parser.add_argument("--laws", type=int, default=0, choices=range(DRAWN // 2 + 1), help="drawn from each law's posterior, for each of the two chains; 0: the one law at the posterior's mean")
    parser.add_argument("--saved", type=Path, metavar="OUT.KIND.npz", help="learn nothing: the laws that an earlier run saved")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--minutes", type=float, default=np.inf, help="stop after three rounds of a kind if it would end later than so many minutes after the start")
    given = parser.parse_args()
    began, cores = time.perf_counter(), len(os.sched_getaffinity(0))
    with ProcessPoolExecutor(cores, mp_context=multiprocessing.get_context("spawn")) as others, ThreadPoolExecutor(cores) as pool:
        records, training, listed = dict(np.load(given.cohort / "records.npz")), np.load(given.cohort / "people.npz")["training"], np.load(given.cohort / "traits.npz").files
        gram, scores = np.load(given.cohort / "gram.npy"), np.load(given.cohort / "scores.npz")
        design, columns, base = columns_of(records, spread_of(gram, int(training.sum())), int(training.sum()))
        held = np.take(np.load(given.cohort / "codes.npy", mmap_mode="r"), np.flatnonzero(~training), axis=1).astype(np.float32)
        print("READ", len(gram), "records", f"{time.perf_counter() - began:.0f} s", flush=True)
        if given.saved and len(given.kinds) > 1:
            parser.error("--saved holds the laws of one kind")
        for kind in given.kinds:
            one_kind(given, kind, sorted((name for name in listed if name.rpartition("_")[0] == kind), key=lambda name: int(name.rpartition("_")[2])), gram, scores, design.names, columns, base, held, others, pool, began)


def sizes_of(learners: list[Learner]) -> np.ndarray:
    return np.array([(learner.parts, learner.together, learner.draws[0], learner.stretches.start, learner.stretches.stop) for learner in learners])


def about(of_draw: list[Products], draw_of: Sequence[int], middles: np.ndarray, squares: np.ndarray, effects: np.ndarray) -> list[Products]:
    """Every draw's products for a likelihood written about its ``middles`` [draws, records], per code, and averaged over how far its chains lie from them, which their mean sum of ``squares`` tells
    (``Products.about``); the chains' ``effects`` are taken into the new unit."""
    found, chain_draws = [], np.asarray(draw_of)
    for draw, own in enumerate(of_draw):
        chains = np.flatnonzero(chain_draws == draw)
        products, effects[chains] = own.about(middles[draw], effects[chains], float(squares[draw]))
        found.append(products)
    return found


class Reads:
    """Where every draw's chains have been since its likelihood was last read, and what each read so far was about: ``middles`` and ``squares`` of ``about``."""

    def __init__(self, draw_of: Sequence[int], draws: int, records: int) -> None:
        self.draw_of, self.chains = draw_of, [np.flatnonzero(np.asarray(draw_of) == draw) for draw in range(draws)]
        self.middles: list[np.ndarray] = []
        self.squares: list[np.ndarray] = []
        self.total, self.square, self.rounds = np.zeros((draws, records)), np.zeros(draws), 0

    def add(self, of_draw: list[Products], means: np.ndarray, effects: np.ndarray, explained: np.ndarray) -> None:
        """One round of all chains."""
        for draw, (own, chains) in enumerate(zip(of_draw, self.chains, strict=True)):
            self.total[draw] += own.per_code(means[chains].mean(axis=0))
            self.square[draw] += np.mean([own.apart(effects[chain], explained[chain]).sum() for chain in chains])
        self.rounds += 1

    def again(self, of_draw: list[Products], effects: np.ndarray) -> list[Products]:
        self.middles.append(self.total / self.rounds)
        self.squares.append(self.square / self.rounds)
        self.total, self.square, self.rounds = np.zeros_like(self.total), np.zeros_like(self.square), 0
        return about(of_draw, self.draw_of, self.middles[-1], self.squares[-1], effects)


def learned(given: argparse.Namespace, kind: str, learners: list[Learner], of_draw: list[Products], draw_of: Sequence[int], names: Sequence[str], columns: np.ndarray, base: np.ndarray,
            others: ProcessPoolExecutor, pool: ThreadPoolExecutor, began: float, reading: float) -> tuple[list[dict], list[Products]]:
    """What every learner found, saved beside the table with what each read of the draws' likelihoods was about, and the draws' products after the last. ``reading`` seconds went into all draws' first
    products."""
    first, chains = of_draw[0], len(draw_of)
    products, deviations = [of_draw[draw] for draw in draw_of], [of_draw[draw].per_deviation() for draw in draw_of]
    laws, pieces, reads = Laws(chains, first), np.empty((chains, len(first.stretches)), int), Reads(draw_of, len(of_draw), len(first.gram))
    effects, explained = np.zeros((chains, len(first.gram))), np.zeros((chains, len(first.stretches)))
    for learner in learners:
        pieces[np.ix_(learner.chains, learner.stretches)] = learner.update.pieces
    before, draws = time.perf_counter(), len({draw for learner in learners for draw in learner.draws})
    for turn in range(given.rounds):
        if turn in (given.rounds // 20, given.rounds // 2) and reads.rounds:
            of_draw = reads.again(of_draw, effects)
            products, deviations = [of_draw[draw] for draw in draw_of], [of_draw[draw].per_deviation() for draw in draw_of]
        for learner in learners:
            rows = rows_of(first, learner.stretches)
            laws.put(learner.chains, learner.stretches, each(learner.update.numbers, columns[rows], base[rows]), rows)
        burn = given.sweeps if turn == 0 else given.sweeps // 8
        slopes, means = swept(products, deviations, laws, effects, explained, burn, given.sweeps, 100_000_000 * (given.seed + 1) + 1_000_000 * turn, pool, columns, pieces)
        reads.add(of_draw, means, effects, explained)
        sampled_at = time.perf_counter()
        for learner, update in zip(learners, others.map(moved, [learner.update for learner in learners], [[slopes[member] for member in learner.members] for learner in learners])):
            learner.update = update
        now = time.perf_counter()
        if turn in (0, 1, 2) or turn % 10 == 9:
            print("ROUND", kind, turn, f"sampling {sampled_at - before:.1f} s, laws {now - sampled_at:.1f} s [{now - began:.0f} s]", flush=True)
        if turn == 2:
            # For the means twice as many chains and those of the given laws, but ten sweeps a round; the products of a round take as long as five more at most. Each of the two later reads of a yes/no trait
            # goes twice through the genotypes, the first one went once.
            ahead = (now - before) * (given.rounds - 3) + (sampled_at - before) * given.last * 2 * (1 + len(GIVEN) * draws / chains) * 15 / (burn + given.sweeps) + 4.0 * reading
            print("AHEAD", kind, f"at most {ahead / 60:.0f} minutes", flush=True)
            if (now - began + ahead) / 60 > given.minutes:
                raise SystemExit(f"{kind} would end after {(now - began + ahead) / 60:.0f} minutes")
        before = now
    found = list(others.map(Update.found, [learner.update for learner in learners]))
    given.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(given.out.with_name(f"{given.out.stem}.{kind}.npz"), names=names, size=sizes_of(learners),
             away=np.array([law["away"] for law in found]), numbers=np.stack([law["numbers"] for law in found]), error=np.stack([law["draws"].std(axis=0) for law in found]),
             draws=np.stack([law["draws"][np.linspace(0, len(law["draws"]) - 1, DRAWN).astype(int)] for law in found]),
             middles=np.array(reads.middles), squares=np.array(reads.squares))
    print("LEARNED", kind, "laws further than one step from the last round", sum(law["away"] > 1.0 for law in found), "of", len(found), f"[{time.perf_counter() - began:.0f} s]", flush=True)
    return found, of_draw


def one_kind(given: argparse.Namespace, kind: str, drawn: list[str], gram: np.ndarray, scores: dict[str, np.ndarray], names: Sequence[str], columns: np.ndarray, base: np.ndarray, held: np.ndarray,
             others: ProcessPoolExecutor, pool: ThreadPoolExecutor, began: float) -> None:
    start, traits = time.perf_counter(), [Trait(given.cohort, name) for name in drawn]
    people = int(traits[0].training.sum())
    if traits[0].cases is None:
        first = Products.of(gram, scores[drawn[0]], traits[0].variance * people, people, 1)
        of_draw: list[Products] = [replace(first, scores=scores[name].astype(np.float64), square=trait.variance * people) for name, trait in zip(drawn, traits)]
    else:
        of_draw = [YesNo.read(given.cohort, trait, gram, 1, pool) for trait in traits]
    first, reading = of_draw[0], time.perf_counter() - start
    level_of_draw = [own.level() for own in of_draw]  # of the first read, as the learners'
    learners, draw_of = learners_of(of_draw, columns.shape[1], given.rounds, given.seed, pool, given.sizes)
    print("KIND", kind, len(drawn), "draws", len(learners), "laws", len(draw_of), "chains", f"[{time.perf_counter() - began:.0f} s]", flush=True)

    if given.saved:
        saved = np.load(given.saved)
        if not np.array_equal(saved["size"], sizes_of(learners)):
            raise ValueError(f"{given.saved} holds the laws of other draws or sizes")
        found = [{"numbers": numbers, "draws": draws} for numbers, draws in zip(saved["numbers"], saved["draws"], strict=True)]
        for middles, squares in zip(saved["middles"], saved["squares"], strict=True):  # each in the unit of the one before
            of_draw = about(of_draw, range(len(of_draw)), middles, squares, np.zeros((len(of_draw), len(gram))))
    else:
        found, of_draw = learned(given, kind, learners, of_draw, draw_of, names, columns, base, others, pool, began, reading)
    deviation_of = [own.per_deviation() for own in of_draw]

    # The means, for two chains of everything: first the learned laws' chains, then those of ``GIVEN`` for every draw.
    own, count = len(draw_of), len(draw_of) + len(GIVEN) * len(drawn)
    order = [*draw_of, *list(range(len(drawn))) * len(GIVEN)]
    products, deviations = [of_draw[draw] for draw in order] * 2, [deviation_of[draw] for draw in order] * 2
    laws, everywhere, whole = Laws(2 * count, first), range(len(first.stretches)), slice(0, len(gram))
    for draw, name in enumerate(drawn):
        middles = [Update("few", level, columns.shape[1], len(first.stretches), given.rounds, given.seed).centre for level in (level_of_draw[draw], float(np.mean(level_of_draw)))]
        for at, law in enumerate((true_law(given.cohort / "laws" / f"{name}.true.npz", traits[draw], of_draw[draw]), *(each(middle, columns, base) for middle in middles))):
            laws.put([own + at * len(drawn) + draw, count + own + at * len(drawn) + draw], everywhere, law, whole)
    effects, explained, total = np.zeros((2 * count, len(gram))), np.zeros((2 * count, len(first.stretches))), np.zeros((2 * count, len(gram)))
    used = max(given.laws, 1)
    each_law = given.last // used
    for turn in range(each_law * used):
        if turn % each_law == 0:
            for learner, law in zip(learners, found):
                rows = rows_of(first, learner.stretches)
                chosen = law["draws"][np.linspace(0, len(law["draws"]) - 1, 2 * given.laws).astype(int)] if given.laws else [law["numbers"]] * 2
                for copy in (0, 1):
                    laws.put([copy * count + chain for chain in learner.chains], learner.stretches, each(chosen[2 * (turn // each_law) + copy], columns[rows], base[rows]), rows)
        _slopes, means = swept(products, deviations, laws, effects, explained, 0, 10, 200_000_000 * (given.seed + 1) + 1_000_000 * turn, pool)
        if turn % each_law >= each_law // 5:
            total += means
    total /= used * (each_law - each_law // 5)
    print("MEANS", kind, f"[{time.perf_counter() - began:.0f} s]", flush=True)

    judged, summed = [], np.empty((count, 3))
    for chain, draw in enumerate(order):
        both = [of_draw[draw].per_code(total[copy * count + chain]).astype(np.float32) @ held for copy in (0, 1)]
        judged.append([traits[draw].judged(score) for score in (0.5 * (both[0] + both[1]), *both)])
        summed[chain] = moments(traits[draw], 0.5 * (both[0] + both[1]))
    lasted, peak = round(time.perf_counter() - start), round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9, 1)
    chains = {(learner.parts, learner.together, chain): None for learner in learners for chain in learner.chains}
    asked = [(parts, together, chain) for parts, together, chain in chains] + [("", label, own + at * len(drawn) + draw) for at, label in enumerate(GIVEN) for draw in range(len(drawn))]
    fresh = not given.out.exists()
    with given.out.open("a", newline="") as file:
        table = csv.writer(file, delimiter="\t", lineterminator="\n")
        if fresh:
            table.writerow(COLUMNS)
        for parts, together, chain in asked:
            (r2, lost), *alone = judged[chain]
            draw = order[chain]
            (true_r2, true_lost), numbers = judged[own + draw][0], [law["numbers"][:4].round(2).tolist() for learner, law in zip(learners, found) if chain in learner.chains]
            learned_from = ("" if together == "true" else 0) if parts == "" else round(len(gram) * together / parts)
            table.writerow([kind, drawn[draw].rpartition("_")[2], traits[draw].cases or "", people, learned_from, parts, together, round(r2, 6), round(true_r2, 6), round(lost, 7), round(true_lost, 7),
                            *(round(one[0], 6) for one in alone), json.dumps(numbers if len(numbers) == 1 else []), lasted, peak, len(os.sched_getaffinity(0)), processor(), commit(), 2 * given.laws or 1])
    lines = []
    for parts, together in [*given.sizes, *(("", label) for label in GIVEN[1:])]:
        ours = [chain for one, other, chain in asked if (one, other) == (parts, together)]
        if len(ours) > 1:
            learned_law, true_one = summed[ours], summed[[own + order[chain] for chain in ours]]
            without = as_one(learned_law.sum(axis=0) - learned_law) - as_one(true_one.sum(axis=0) - true_one)
            lines.append([kind, len(ours), 0 if parts == "" else round(len(gram) * together / parts), parts, together, round(float(as_one(learned_law.sum(axis=0))), 6), round(float(as_one(true_one.sum(axis=0))), 6),
                          round(float(np.sqrt((len(ours) - 1) * without.var())), 6), people, commit()])
            print("GENOME", kind, "of", len(ours), "stretches, parts", parts or "-", "together", together, "r2", lines[-1][5], "true law", lines[-1][6], "less it", round(lines[-1][5] - lines[-1][6], 5), "standard error", lines[-1][7], flush=True)
        gaps = np.array([judged[chain][0][0] - judged[own + order[chain]][0][0] for one, other, chain in asked if (one, other) == (parts, together)])
        noise = np.array([judged[chain][1][0] - judged[chain][2][0] for one, other, chain in asked if (one, other) == (parts, together)])
        if gaps.size > 1:
            # Draws that share a law share its luck, so the error is that between groups; one group alone has none.
            groups = gaps.reshape(-1, together if parts != "" else 1).mean(axis=1)
            error = round(float(groups.std(ddof=1) / np.sqrt(groups.size)), 5) if groups.size > 1 else "none, one law"
            print("LOSS", kind, "parts", parts or "-", "together", together, "draws", gaps.size, "r2 less the truth", round(float(gaps.mean()), 5), "standard error", error,
                  "by draw", np.round(gaps, 4).tolist(), "chains apart", round(float(np.sqrt(np.mean(np.square(noise)))), 5), flush=True)
    print("TRUTH", kind, "r2", [round(judged[own + draw][0][0], 4) for draw in range(len(drawn))], f"most memory {peak} GB [{time.perf_counter() - began:.0f} s]", flush=True)
    genome = given.out.with_name(f"{given.out.stem}.genome.tsv")
    fresh = not genome.exists()
    with genome.open("a", newline="") as file:
        csv.writer(file, delimiter="\t", lineterminator="\n").writerows([["kind", "stretches", "learned_from", "parts", "together", "r2", "true_r2", "error_of_difference", "people", "commit"]] * fresh + lines)
    for learner, law in zip(learners, found):
        if learner.parts == 1 and not given.saved:
            print("LAW", kind, "together", learner.together, "from draw", learner.draws[0], json.dumps(told(law, names)), flush=True)


if __name__ == "__main__":
    main()
