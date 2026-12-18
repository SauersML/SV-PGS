"""Do 90 % ranges by variant type hold when effects and law are drawn in turn, and what does that cost?

    python -m benchmarks.averages.own_joint COHORT OUT.tsv TRAIT... --starts --laws 10 --joint 300/16

Made from ``type_findings``: the true law, and the joint chain under the learner's own prior, half of its chains from ``few`` and half from ``many``. The same traits as in ``own_laws``, in the same order.

Rules, written before the first number:
1. A trait counts only where the chains agree: ``apart``, the scatter of all chains together over that within one, below 1.2 for each of the law's four own numbers and for both of the structural column (the
   usual limit for calling chains mixed; 1 is perfect). How many traits drop out is told, and the table is made without that condition too.
2. The joint chain is worth its time only if it holds the variance of a group in .84 to .96 of the traits where laws drawn once (``own 16`` of ``own_laws``) do not, on the same traits.
   Where the true law's own ranges hold in more than .96 of the same traits, only the lower end counts.
3. If fewer than half of the traits agree, it decides nothing about ranges, and that is the result.
Expected: every variance held in .85 to .95, the structural share in .65 to .80, as with laws drawn once, because the learner's prior is the same. A third of the traits drop out. One to eight minutes a trait.
Open beforehand: in one test on measured traits this chain's log odds of acting come out too high. So a wider range here proves nothing by itself; a range that misses in the same way as the others does."""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.averages import joint_law, learn_on_genotypes
from benchmarks.judge import beyond
from benchmarks.averages.learn_law import Law, Products, columns_of, each, learn, schedule, spread_of, swept, true_law
from benchmarks.averages.yes_no import YesNo
from benchmarks.law_test import STRUCTURAL, SV_FACTOR, TRAITS, Trait, commit, drawn, own_factors, pieces
from benchmarks.prior_regions import SEED
from benchmarks.simulate import CODES_PER_ALLELE
from benchmarks.variant_effects import SOURCE, known
from sv_pgs import law_learning, posterior_chains
from sv_pgs.effect_law import ACTING, FREQUENCY_SLOPE
from sv_pgs.effects_by_type import ALL, Layout, Tally, quantities, variant_types
from sv_pgs.fit_model import DRAW_COUNT

SWEEPS, SETTLED, OF_A_LAW = 10, 10, 3
"""Sweeps of a round, the rounds before the first draw, and those under each law, the first of which settles."""
POINTS = (0.025, 0.05, 0.5, 0.95, 0.975)
COLUMNS = ("trait", "start", "rounds", "share", "commit", "seconds", "type", "quantity", "truth", "acting", "mean", "sd", *(f"at_{point:g}" for point in POINTS), "mean_1", "mean_2")


def layout_of(records: dict[str, np.ndarray]) -> Layout:
    names, length = np.array([str(name).removeprefix("sv_") for name in records["class_names"]]), records["sv_length"].astype(np.float64)
    return Layout.of(variant_types(names[records["kind"]], length), records["chromosome"].astype(np.int64), records["position"].astype(np.int64), records["frequency"], length)


def effects_of(products: Products, laws: Sequence[Law], seed: int, pool: ThreadPoolExecutor) -> np.ndarray:
    """Draws of all effects per code, [draws, records], ``OF_A_LAW`` - 1 under each of the ``laws``, from one chain. A yes/no trait's likelihood is written about the effects' means in the rounds
    before the first draw."""
    effect, explained, early, square, found = np.zeros(len(products.gram)), np.zeros(len(products.stretches)), np.zeros(len(products.gram)), 0.0, []
    prior = cache(products.priors(laws[0]))
    for turn in range(-SETTLED, OF_A_LAW * len(laws)):
        if turn == 0:
            products, effect = products.about(products.per_code(early / SETTLED), effect, square / SETTLED)
        if turn >= 0 and turn % OF_A_LAW == 0:
            prior = cache(products.priors(laws[turn // OF_A_LAW]))
        early += swept(products, prior, effect, explained, 0, SWEEPS, seed + 1000 * (turn + SETTLED), pool)[1]
        square += products.apart(effect, explained).sum() if turn < 0 else 0.0
        if turn >= 0 and turn % OF_A_LAW:
            found.append(products.per_code(effect).astype(np.float32))
    return np.stack(found)


def between(gram: np.ndarray, effects: np.ndarray, index: np.ndarray, types: int, people: int, pool: ThreadPoolExecutor) -> np.ndarray:
    """The covariances [types, types, draws] over the people between what the types of records give them, from the records' products and ``effects`` [draws, records] per code."""
    order, ends = np.argsort(index, kind="stable"), np.cumsum(np.bincount(index, minlength=types))
    spans = [slice(end - count, end) for end, count in zip(ends, np.bincount(index, minlength=types))]
    of_types = [effects[:, order[span]].T for span in spans]

    def one(rows: slice) -> np.ndarray:
        table, own, found = np.take(gram[rows], order, axis=1), effects[:, rows].T.astype(np.float64), np.zeros((types, types, len(effects)))
        for other, (span, theirs) in enumerate(zip(spans, of_types)):
            np.add.at(found[:, other], index[rows], own * (table[:, span] @ theirs))
        return found

    with threadpool_limits(1, user_api="blas"):
        return sum(pool.map(one, pieces(len(gram)))) / people


def in_package(cohort: Path, store: Path, name: str, seed: int) -> tuple[law_learning.Learned, np.ndarray, np.ndarray, np.ndarray, float]:
    """The package's own fit of a measured trait: what it learned, the law's columns and log scale for every record of the cohort, its draws of all effects per code [draws, records], one start's after the
    other's, and its seconds."""
    found = []
    with learn_on_genotypes.opened(cohort, store, name) as problem:
        records = problem.records["kind"].size

        def work(engine: learn_on_genotypes.Engine) -> None:
            began, (_design, columns, base) = time.perf_counter(), learn_on_genotypes.columns_of(problem, engine, [])
            learned, draws = law_learning.learn(engine.trait, columns, base, seed=seed), np.zeros((engine.rows.size, DRAW_COUNT), dtype=np.float32)
            print("SETTLED", name, json.dumps({
                "laws": [np.round(one["numbers"][:4], 2).tolist() for one in learned.laws], "away": [one["away"] for one in learned.laws], "near": [one["near"] for one in learned.laws],
                "rounds": learned.laws[0]["rounds"], **learned.verdict._asdict()}), flush=True)
            learned.chains.hold_at([one["numbers"] for one in learned.laws])
            posterior_chains.sample_further(learned.chains, draws, seed)
            of_starts = np.argsort(np.arange(DRAW_COUNT) % posterior_chains.CHAINS, kind="stable")
            # A record that is not in the fit has no effect.
            whole, scale, effects = np.zeros((records, columns.shape[1])), np.full(records, -100.0), np.zeros((DRAW_COUNT, records), dtype=np.float32)
            whole[engine.rows], scale[engine.rows], effects[:, engine.rows] = columns[:], base, draws.T[of_starts] / engine.scales
            found.append((learned, whole, scale, effects, round(time.perf_counter() - began, 1)))

        learn_on_genotypes.on_genotypes(problem, SEED, work)
    return found[0]


def expected(law: Law, structural: np.ndarray) -> dict[str, float]:
    """What a law expects of all records together: the share that acts, the genetic value's variance without LD, and the part of it in structural variants."""
    chance, middle, width, small = law
    variance = chance * np.exp(middle + 0.5 * width**2) + (1.0 - chance) * np.exp(small)
    return {"acting": float(np.mean(chance)), "genetic_variance": float(variance.sum()), "structural_share": float(variance[structural].sum() / variance.sum())}


def said(draws: np.ndarray, names: Sequence[str]) -> dict[str, np.ndarray]:
    """What ``draws`` [draws, numbers] of a law's numbers say about where effects come from: the logarithm of what a column does to an effect's expected square is ``effect_law.factors``'."""
    first = draws.shape[1] - 2 * len(names)
    logs = {name: draws[:, first + names.index(name)] / (1.0 + np.exp(draws[:, 0])) + draws[:, first + len(names) + names.index(name)] for name in ("frequency", "SV")}
    return {"frequency_power": logs["frequency"] + FREQUENCY_SLOPE[0], "structural_factor": np.exp(logs["SV"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("traits", nargs="+")
    parser.add_argument("--starts", nargs="*", default=["few"])
    parser.add_argument("--rounds", type=schedule, nargs="+", default=[(65, 8)], help="``learn_law``'s")
    parser.add_argument("--sweeps", type=int, default=40)
    parser.add_argument("--laws", type=int, default=40, help="drawn for each of the two chains")
    parser.add_argument("--joint", type=schedule, help="rounds and chains of ``joint_law``, as 300/16: effects and laws drawn in turn")
    parser.add_argument("--store", type=Path, help="the cohort's genotypes, for the package's own fit of the measured traits")
    given = parser.parse_args()
    began, held = time.perf_counter(), {name: dict(np.load(given.cohort / f"{name}.npz")) for name in ("records", "spreads", "scores", "traits", "people")}
    records, spread, left, gram = held["records"], held["spreads"]["spread"], held["spreads"]["left"], np.load(given.cohort / "gram.npy")
    people = int(held["people"]["training"].sum())
    layout, (design, columns, base), structural = layout_of(records), columns_of(records, spread_of(gram, people), people), records["kind"] >= STRUCTURAL
    codes, revision, diagonal = np.load(given.cohort / "codes.npy", mmap_mode="r"), commit(), np.diag(gram).astype(np.float64)
    # A record that doesn't vary in training isn't in a fit: its drawn effect is 0, and its true one the largest of all, because the law's variance per allele grows without end towards such records.
    layout = replace(layout, parts=layout.parts.multiply(diagonal > 0.0).tocsr())
    print("READ", len(gram), "records", f"{time.perf_counter() - began:.0f} s", flush=True)
    given.out.parent.mkdir(parents=True, exist_ok=True)
    # A joint chain of a yes/no trait reads the genotypes on its way, which takes threads that no chain has.
    with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool, ThreadPoolExecutor(4) as reading, given.out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        writer.writerow(COLUMNS)

        def found_in(effects: np.ndarray, weights: np.ndarray, people: int, size: float) -> dict[tuple[str, str], np.ndarray]:
            """The quantities in every one of the draws ``effects`` [draws, records] per code, with each record's random ``weights``; and of each group its ``share`` as a variance, and ``apart``, the sum
            of its records' own variances, without what LD between them adds."""
            tally = Tally(layout, len(effects))
            for rows in pieces(len(gram), 8192):
                squares = np.square(effects[:, rows].T.astype(np.float64))
                tally.add(rows.start, squares * diagonal[rows, None] / people, squares * CODES_PER_ALLELE**2, weights[rows])
            told = quantities(tally, between(gram, effects, layout.index, len(layout.types), people, pool), size)
            for group, places in layout.groups().items():
                told |= {(group, "variance"): told[group, "share"] * told[ALL, "genetic_variance"], (group, "apart"): tally.held[places].sum(axis=(0, 2)) * size**2}
            return told

        for name in given.traits:
            trait, (kind, seed) = Trait(given.cohort, name), name.rsplit("_", 1)
            people, laws, effects = int(trait.training.sum()), *drawn(kind, int(seed), records, spread, left)[:2]
            acting = np.flatnonzero(effects)
            genetic = effects[acting] @ (codes[acting].astype(np.float32) / CODES_PER_ALLELE)
            if not np.allclose(genetic - genetic.mean(), held["traits"][f"genetic_{name}"], atol=1e-4 * genetic.std()):
                raise ValueError(f"{name}: these aren't the effects that made it")
            products = Products.of(gram, held["scores"][name], trait.variance * people, people, 1) if trait.cases is None else YesNo.read(given.cohort, trait, gram, 1, pool)
            # An effect is counted in standard deviations of what the covariates leave of the trait, a disease's in those of the liability.
            size = 1.0 / np.sqrt(trait.variance) if trait.cases is None else 1.0 / trait.slope
            own = size if trait.cases is None else 1.0
            true = found_in((effects / CODES_PER_ALLELE)[None].astype(np.float32), np.ones((len(gram), 1)), people, own)
            chance, variance = laws["true"]
            source = known(layout, chance * variance * diagonal / CODES_PER_ALLELE**2 / people, chance * variance, np.eye(len(layout.types)), own)
            truths = {key: source[key] if key[1] in SOURCE else float(values[0]) for key, values in true.items()}
            law = true_law(given.cohort / "laws" / f"{name}.true.npz", trait, products)
            truths |= {("law", quantity): value * (size**2 if quantity == "genetic_variance" else 1.0) for quantity, value in expected(law, structural).items()}

            _heritability, _cases, (*_rest, power, factors) = TRAITS[kind]
            factors = own_factors(factors, records, list(TRAITS).index(kind), int(seed)) if isinstance(factors, str) else factors
            truths |= {("law", "frequency_power"): power, ("law", "structural_factor"): factors.get("SV", SV_FACTOR)}
            true_counts = {group: int(np.isin(layout.index[acting], places).sum()) for group, places in layout.groups().items()}

            def write(start: str, rounds: int, share: int, seconds: float, chains: list[list[Law]], effects: np.ndarray | None = None, numbers: np.ndarray | None = None) -> None:
                """The rows of ``effects`` [draws, records], those of a chain under each list of laws where they aren't given; as many of the draws belong to every law. ``numbers``: all draws of the laws' own."""
                began = time.perf_counter()
                if effects is None:
                    effects = np.concatenate([effects_of(products, laws, 7_000_000 * copy, pool) for copy, laws in enumerate(chains, 1)])
                sampled = time.perf_counter()
                found = found_in(effects, np.random.default_rng(0).exponential(size=(len(gram), len(effects))), people, size)
                expectations = [expected(law, structural) for laws in chains for law in laws]
                for quantity in expectations[0]:
                    scale = size**2 if quantity == "genetic_variance" else 1.0
                    found["law", quantity] = np.repeat([scale * one[quantity] for one in expectations], len(effects) // len(expectations))
                if numbers is not None:
                    found |= {("law", quantity): values for quantity, values in said(numbers, design.names).items()}
                for (group, quantity), values in found.items():
                    first, second = np.split(values, 2)
                    writer.writerow([name, start, rounds, share, revision, round(seconds, 1), group, quantity, *(f"{value:.6g}" for value in (
                        truths[group, quantity], true_counts.get(group, acting.size), values.mean(), values.std(ddof=1), *np.quantile(values, POINTS, method="weibull"), first.mean(), second.mean()))])
                file.flush()
                short = {" ".join(key): [float(f"{value:.4g}") for value in (truths[key], *np.quantile(found[key], (0.025, 0.5, 0.975)))]
                         for key in (("all", "genetic_variance"), ("all_structural", "share"), ("all_structural", "ratio_to_small"), ("all_structural", "variants_with_50%"), ("law", "acting"))}
                print("FOUND", name, start, f"{rounds}/{share}", json.dumps({"truth, 2.5%, 50%, 97.5%": short, "learning": round(seconds, 1), "drawing": round(sampled - began, 1), "counting": round(time.perf_counter() - sampled, 1)}), flush=True)

            write("true law", 0, 1, 0.0, [[law] * given.laws] * 2)
            for start, (rounds, share) in product(given.starts, given.rounds):
                learned = learn(products, columns, base, start, rounds, given.sweeps, pool, 11, share, ACTING)
                chosen = learned["draws"][np.linspace(0, len(learned["draws"]) - 1, 2 * given.laws).astype(int)]
                write(start, rounds, share, learned["seconds"], [[each(numbers, columns, base) for numbers in chosen[copy::2]] for copy in range(2)], numbers=learned["draws"])
            if given.joint is not None:
                (rounds, count), its = given.joint, products if trait.cases is None else YesNo.read(given.cohort, trait, gram, 1, reading)
                for way, before in (("joint", None),):
                    began, found = time.perf_counter(), joint_law.joint(its, columns, base, rounds, count, pool, before=before)
                    seconds, held_out = time.perf_counter() - began, ~trait.training
                    outside = np.take(codes, np.flatnonzero(held_out), axis=1).astype(np.float32)
                    names = [*design.names]
                    at = [0, 1, 2, 3, 4 + names.index("SV"), 4 + len(names) + names.index("SV")]
                    print("APART", name, *(f"{value:.3f}" for value in found["apart"][at]), f"taken {found['taken']:.2f} carried {found['carried']:.2f}", flush=True)
                    truth = beyond(trait.covariates, trait.truth)
                    means = np.stack([found["means"][first::2].mean(axis=0) for first in range(2)] + [found["means"].mean(axis=0)]).astype(np.float32) @ outside
                    few, many, score = (beyond(trait.covariates, one) for one in means)
                    low, high = np.quantile(np.stack([beyond(trait.covariates, one) for one in found["states"] @ outside]), (0.05, 0.95), axis=0, method="weibull")
                    r2 = [float(np.corrcoef(truth, one)[0, 1] ** 2) for one in (score, few, many)]
                    print("PEOPLE", name, way, f"{r2[0]:.5f} {np.mean((low <= truth) & (truth <= high)):.5f} {float(truth @ score / (score @ score)):.5f} 0 {seconds:.1f}", flush=True)
                    print("STARTS", name, *(f"{value:.5f}" for value in r2[1:]), flush=True)
                    # One start's chains, then the other's.
                    states, numbers = (values.reshape(count, -1, values.shape[1])[np.argsort(np.arange(count) % 2, kind="stable")] for values in (found["states"], found["draws"]))
                    some = numbers[:, np.linspace(0, numbers.shape[1] - 1, joint_law.STATES).astype(int)]
                    write(way, rounds, count, seconds, [[each(own, columns, base) for own in half.reshape(-1, half.shape[2])] for half in np.split(some, 2)],
                          states.reshape(-1, len(gram)), found["draws"])
            if given.store is not None and trait.cases is None:
                try:
                    learned, whole, scale, kept, seconds = in_package(given.cohort, given.store, name, 11)
                except FloatingPointError as error:  # as a call loses this trait and fits the next
                    print("LOST", name, error, flush=True)
                    continue
                rounds, middles = learned.laws[0]["rounds"], [[each(one["numbers"], whole, scale)] for one in learned.laws]
                write("package", rounds, law_learning.SHARE, seconds, middles, kept)
                write("package's middle", rounds, law_learning.SHARE, 0.0, [law * given.laws for law in middles])
                write("package's laws", rounds, law_learning.SHARE, 0.0, [
                    [each(numbers, whole, scale) for numbers in one["draws"][np.linspace(0, len(one["draws"]) - 1, given.laws).astype(int)]] for one in learned.laws],
                    numbers=np.concatenate([one["draws"] for one in learned.laws]))


if __name__ == "__main__":
    main()
