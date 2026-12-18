"""What can the traits of one cohort tell each other about a class of variants? Exact learning, so that nothing else is in the comparison.

A weak trait alone can't tell whether a class of its variants deserves a prior of its own (``own_class``). Here ``TRAITS`` traits of the
same people have effects drawn independently, in one of three ``WORLDS``. A trait's class, some of the region's structural variants, has
a distance from the trait's other records: in the log odds of an effect, and in the log variance of one. The ways to learn it:

- ``together``: the distance is 0, one prior for all of a trait's records.
- ``own``: every trait learns its class alone, with any share of effects and any variance as likely before (``own_class``).
- ``of_1``, ``of_5``, ``of_15``, ``of_60``: so many traits learn it together. A trait's distance is normal around a middle, and the middle
  around 0, each with a standard deviation that is learned too: one of ``WIDTHS``, as likely before. So a trait keeps what is its own.
- ``given``: the true distance is known, and nothing else. No sharing can bring more.
- ``best``: the whole true prior is known.

Every trait is in every size of group, so all of them are compared on the same traits. All ways know how the variance falls with the frequency.

    python -m benchmarks.prior_study.shared_class --cohort COHORT --heritabilities 0.005 --cohorts 0 --out traits.tsv
"""
from __future__ import annotations

import argparse
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numba
import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.judge import accuracy_beyond
from benchmarks.prior_study.arms import Cohort
from benchmarks.prior_study.ceiling import ALL_GIVEN, CAUSAL, conditional_terms, linked, posterior_mean, sweep_once
from benchmarks.prior_study.medium_svs import START_STRENGTH
from benchmarks.prior_study.own_class import FAR, KINDS, OWN, STEPS, WIDTHS, learned_mean
from benchmarks.prior_study.shared_class_tables import COLUMNS, GROUPS, TRAITS, WAYS
from benchmarks.prior_study.tagging import SV, all_counts, products
from benchmarks.prior_study.traits import ALPHA, STUDY_SEED
from benchmarks.summarize import table_text

WORLDS = {"same": ("apart",), "half": ("apart", "alike"), "none": ("alike",)}
"""The kinds of ``own_class`` that the traits have in turn: the class differs in every trait, in every second one, or in none."""


@numba.njit(cache=True, nogil=True)
def told(sums, odds, size) -> float:
    """What effects say of their log odds and log variance: of ``sums[0]`` records ``sums[1]`` have one, and the squares add up to ``sums[2]``."""
    return sums[1] * (odds - 0.5 * size) - sums[0] * np.logaddexp(0.0, odds) - 0.5 * sums[2] * np.exp(-size)


@numba.njit(cache=True, nogil=True)
def of_a_trait(place, sums, middle, spread) -> float:
    """The log density of a trait's numbers given its effects: ``place[0]`` the others' log odds and log variance, with the prior of
    ``own_class.log_evidence``, and ``place[1]`` the class's distance from them."""
    odds, size = place[0, 0], place[0, 1]
    before = odds - 2.0 * np.logaddexp(0.0, odds) - size - np.exp(-size)
    return before + told(sums[0], odds, size) + told(sums[1], odds + place[1, 0], size + place[1, 1]) - 0.5 * np.sum((place[1] - middle) ** 2) / spread**2


@numba.njit(cache=True, nogil=True)
def learn(place, sums, middle, wide) -> None:
    """Moves in place all numbers of the prior by steps that keep their law given the effects. ``wide`` holds the standard deviations of
    the traits around the middle and of the middle around 0; if the first is infinite, the distances are given and stay."""
    traits, free = len(place), np.isfinite(wide[0])
    for _step in range(STEPS):
        for t in range(traits):
            now = of_a_trait(place[t], sums[t], middle, wide[0])
            for move in range(3 if free else 1):  # both at one distance, the others alone, the class alone
                effects = sums[t, 0, 1] * (move != 2) + sums[t, 1, 1] * (move != 1)
                for part in range(2):
                    step = 2.4 / np.sqrt(1.0 + effects + (move > 0) / wide[0] ** 2) * np.random.standard_normal()
                    others, own = place[t, 0, part], place[t, 1, part]
                    if move != 2:
                        place[t, 0, part] += step
                    if move > 0:
                        place[t, 1, part] += step if move == 2 else -step
                    then = of_a_trait(place[t], sums[t], middle, wide[0])
                    if np.log(np.random.random()) < then - now:
                        now = then
                    else:
                        place[t, 0, part], place[t, 1, part] = others, own
        if not free:
            continue
        for part in range(2):
            # The middle alone, and then with all distances: where the traits lie close around it, it can't leave them behind.
            sharp = traits / wide[0] ** 2 + 1.0 / wide[1] ** 2
            middle[part] = place[:, 1, part].sum() / wide[0] ** 2 / sharp + np.random.standard_normal() / np.sqrt(sharp)
            step = 2.4 / np.sqrt(1.0 + sums[:, 1, 1].sum() + 1.0 / wide[1] ** 2) * np.random.standard_normal()
            moved = np.array([step, 0.0]) if part == 0 else np.array([0.0, step])
            change = -0.5 * ((middle[part] + step) ** 2 - middle[part] ** 2) / wide[1] ** 2
            for t in range(traits):
                at = place[t, 0] + place[t, 1]
                change += told(sums[t, 1], at[0] + moved[0], at[1] + moved[1]) - told(sums[t, 1], at[0], at[1])
            if np.log(np.random.random()) < change:
                middle[part] += step
                place[:, 1, part] += step
        # The spread given the distances, and then with them, each at as many spreads from the middle as before.
        wide[0] = _drawn_width(np.sum((place[:, 1] - middle) ** 2), 2 * traits)
        other, change = WIDTHS[np.random.randint(WIDTHS.size)], 0.0
        for t in range(traits):
            at, further = place[t, 0] + place[t, 1], place[t, 0] + middle + (place[t, 1] - middle) * other / wide[0]
            change += told(sums[t, 1], further[0], further[1]) - told(sums[t, 1], at[0], at[1])
        if np.log(np.random.random()) < change:
            place[:, 1] = middle + (place[:, 1] - middle) * other / wide[0]
            wide[0] = other
        wide[1] = _drawn_width(np.sum(middle**2), 2)


@numba.njit(cache=True, nogil=True)
def _drawn_width(squares, count) -> float:
    """One of ``WIDTHS``, given ``count`` normal numbers whose squares add up to ``squares``."""
    weight = -count * np.log(WIDTHS) - 0.5 * squares / WIDTHS**2
    weight = np.cumsum(np.exp(weight - weight.max()))
    return WIDTHS[min(np.searchsorted(weight, np.random.random() * weight[-1]), WIDTHS.size - 1)]


@numba.njit(cache=True, nogil=True)
def shared_mean(gram, scores, noise, level, group, distance, free, starts, partners, burn, sweeps, seed):
    """[traits, records] every effect's posterior mean, [traits, 2, 2] the mean of ``of_a_trait``'s numbers, and those of the middle and of
    the two standard deviations. ``distance`` [traits, 2] is where the class begins in each trait, and where it stays unless ``free``."""
    np.random.seed(seed)
    traits, records = scores.shape
    beta, field, mean, present = np.zeros((traits, records)), scores.copy(), np.zeros((traits, records)), np.zeros(records)
    conditional, offset, causal, variance = np.zeros((traits, records)), np.full((traits, records), -np.inf), np.empty(records), np.empty(records)
    place, sums, middle, wide = np.empty((traits, 2, 2)), np.zeros((traits, 2, 3)), np.zeros(2), np.array([1.0 if free else np.inf, 1.0])
    learned, above = np.zeros((traits, 2, 2)), np.zeros(4)
    for t in range(traits):
        place[t, 0, 0], place[t, 0, 1] = np.log(CAUSAL / (1.0 - CAUSAL)), 0.0
        place[t, 1] = distance[t]
        middle += distance[t] / traits
    room = int(np.diff(starts).max())
    here, there = np.empty(room), np.empty(room)
    for sweep in range(-1, burn + sweeps):
        for t in range(traits if sweep >= 0 else 0):
            sweep_once(field[t], gram, noise, offset[t], conditional[t], beta[t], starts, partners, here, there, mean[t], present, sweep >= burn)
            sums[t] = 0.0
            for j in range(records):
                if level[j] > 0.0:
                    sums[t, group[j], 0] += 1.0
                    if beta[t, j] != 0.0:
                        sums[t, group[j], 1] += 1.0
                        sums[t, group[j], 2] += beta[t, j] ** 2 / level[j]
        if sweep >= 0:
            learn(place, sums, middle, wide)
        for t in range(traits):
            both = np.array([[place[t, 0, 0], place[t, 0, 1]], [place[t, 0, 0] + place[t, 1, 0], place[t, 0, 1] + place[t, 1, 1]]])
            share, times = np.minimum(1.0 / (1.0 + np.exp(-both[:, 0])), 1.0 - 1e-12), np.exp(both[:, 1])
            for j in range(records):
                causal[j], variance[j] = share[group[j]], times[group[j]] * level[j]
            conditional_terms(gram, noise, causal, variance, conditional[t], offset[t])
        if sweep >= burn:
            learned += place
            above += np.array([middle[0], middle[1], np.log(wide[0]), np.log(wide[1])])
    return mean / sweeps, learned / sweeps, above / sweeps


def drawn(world: str, size: int, cohort: int, structural: np.ndarray, spread: np.ndarray, frequency: np.ndarray, heritability: float) -> dict[str, np.ndarray]:
    """A cohort's traits: ``causal``, ``variance`` and ``effects`` are [traits, records]. All have the same class, and a trait has the same chances in every setting."""
    members = np.zeros(frequency.size, dtype=np.int64)
    members[np.random.default_rng([STUDY_SEED, 7_200, cohort]).permutation(np.flatnonzero(structural & (spread > 0)))[:size]] = 1
    fall, kinds = np.exp(ALPHA * np.log(2.0 * frequency * (1.0 - frequency))), WORLDS[world]
    causal, variance, effects, distance = (np.empty((TRAITS, width)) for width in (frequency.size, frequency.size, frequency.size, 2))
    for t in range(TRAITS):
        share, ratio = KINDS[kinds[t % len(kinds)]]
        causal[t], variance[t] = np.where(members == 1, share, CAUSAL), fall * np.where(members == 1, ratio, 1.0)
        variance[t] *= heritability / np.sum(causal[t] * variance[t] * spread)
        rng = np.random.default_rng([STUDY_SEED, 7_201, cohort, t])
        effects[t] = np.where(rng.random(frequency.size) < causal[t], rng.standard_normal(frequency.size) * np.sqrt(variance[t]), 0.0)
        distance[t] = np.log(share / (1.0 - share)) - np.log(CAUSAL / (1.0 - CAUSAL)), np.log(ratio)
    return {"group": members, "causal": causal, "variance": variance, "effects": effects, "distance": distance}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heritabilities", type=float, nargs="+", required=True)
    parser.add_argument("--cohorts", type=int, nargs="+", required=True, help="numbers of the draws of a class and its traits")
    parser.add_argument("--worlds", nargs="+", choices=WORLDS, default=list(WORLDS))
    parser.add_argument("--sizes", type=int, nargs="+", default=[11, 44, 176])
    parser.add_argument("--people", type=int, default=10_000)
    parser.add_argument("--sweeps", type=int, default=1_500)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    cohort = Cohort.open(args.cohort, "truth", args.people)
    counts, structural, frequency = all_counts(cohort), cohort.variants["cls"] == SV, cohort.table["frequency"]
    trained, held = counts[:, cohort.training], counts[:, cohort.test].astype(np.float32)
    covariates, burn = cohort.covariates[cohort.test], args.sweeps // 5
    cells = [(heritability, number, size, world) for heritability in args.heritabilities for number in args.cohorts for size in args.sizes for world in args.worlds]
    spread = trained.var(axis=1)
    drawings = [drawn(world, size, number, structural, spread, frequency, heritability) for heritability, number, size, world in cells]
    rest = np.concatenate([[np.sqrt(1.0 - heritability) * np.random.default_rng([STUDY_SEED, 7_202, number, t]).standard_normal(args.people) for t in range(TRAITS)] for heritability, number, *_rest in cells])
    effects = np.concatenate([drawing["effects"] for drawing in drawings]).astype(np.float32)
    gram, scores = products(trained, effects @ trained.astype(np.float32) + rest, cohort.covariates[cohort.training])
    single, places = gram.astype(np.float32), linked(gram)
    fall = np.where(np.diag(gram) > 0, np.exp(ALPHA * np.log(2.0 * frequency * (1.0 - frequency))), 0.0)
    print(f"{args.people} people, {len(gram)} records, {len(effects)} traits: products done", flush=True)

    def chains(at: int, way: str, first: int, count: int) -> tuple[list[np.ndarray], np.ndarray]:
        """The two chains' scores in the held-out people, and the distances learned. The second begins far from the other records."""
        heritability, number, size, _world = cells[at]
        noise, drawing, members = 1.0 - heritability, drawings[at], slice(first, first + count)
        level = fall * START_STRENGTH * noise / np.mean((fall * np.diag(gram))[fall > 0])
        score, shown, distances = np.ascontiguousarray(scores[:, TRAITS * at + first : TRAITS * at + first + count].T), [], []
        for far in (False, True):
            seed, given = 100_000 * number + 1_000 * first + 10 * size + far, way in ("together", "given")
            if way == "best":
                mean = posterior_mean(single, score[0], noise, drawing["causal"][first], drawing["variance"][first], *places, burn, args.sweeps, seed, ALL_GIVEN)[0][None]
            elif way == "own":
                mean, learned, _shared = learned_mean(single, score[0], noise, level, drawing["group"], OWN, *places, burn, args.sweeps, seed, FAR if far else CAUSAL)
                mean = mean[None]
            else:
                start = drawing["distance"][members] if way == "given" else np.zeros((count, 2))
                if far and not given:
                    start[:, 0] = np.log(FAR / (1.0 - FAR)) - np.log(CAUSAL / (1.0 - CAUSAL))
                mean, learned, _above = shared_mean(single, score, noise, level, drawing["group"], start, not given, *places, burn, args.sweeps, seed)
                distances.append(learned[:, 1])
            shown.append(mean.astype(np.float32) @ held)
        return shown, np.mean(distances, axis=0) if distances else np.full((count, 2), np.nan)

    def judged(at: int, way: str, first: int, count: int) -> tuple[int, str, int, list[dict], float]:
        started, (shown, distances) = time.perf_counter(), chains(at, way, first, count)
        true, rows = effects[TRAITS * at + first : TRAITS * at + first + count] @ held, []
        for t in range(count):
            near, far = (chain[t].astype(np.float64) for chain in shown)
            r2 = [accuracy_beyond(covariates, true[t].astype(np.float64), score)[0] for score in (0.5 * (near + far), near, far)]
            rows.append({way: r2[0], f"{way}_far_less_near": r2[2] - r2[1], f"{way}_odds": distances[t, 0], f"{way}_size": distances[t, 1]})
        return at, way, first, rows, time.perf_counter() - started

    tasks = [(at, way, first, count) for at in range(len(cells)) for way, count in sorted(({way: 1 for way in WAYS} | GROUPS).items(), key=lambda item: -item[1]) for first in range(0, TRAITS, count)]
    left, seconds, table = Counter(task[0] for task in tasks), Counter(), [[{} for _t in range(TRAITS)] for _cell in cells]
    with threadpool_limits(1), ThreadPoolExecutor(args.workers) as pool, open(args.out, "a") as out:
        for done in as_completed([pool.submit(judged, *task) for task in tasks]):
            at, way, first, rows, took = done.result()
            for t, row in enumerate(rows, first):
                table[at][t] |= row
            seconds[cells[at][0], way] += took
            left[at] -= 1
            if left[at] == 0:  # a setting is written whole or not at all
                heritability, number, size, world = cells[at]
                inside, whole = effects[TRAITS * at : TRAITS * (at + 1)] * (drawings[at]["group"] == 1), slice(TRAITS * at, TRAITS * (at + 1))
                part = np.var(inside @ held, axis=1) / np.maximum(np.var(effects[whole] @ held, axis=1), 1e-300)
                known = [{"world": world, "size": size, "heritability": heritability, "cohort": number, "trait": t, "kind": WORLDS[world][t % len(WORLDS[world])],
                          "with_effect": int(np.count_nonzero(inside[t])), "class_part": float(part[t])} for t in range(TRAITS)]
                text = table_text(COLUMNS, [{**one, **{name: float(value) for name, value in row.items()}} for one, row in zip(known, table[at])])
                print(text if out.tell() == 0 else text.split("\n", 1)[1], file=out, end="", flush=True)
                table[at] = []
                print(f"{cells[at]} done", flush=True)
    for (heritability, way), took in sorted(seconds.items()):
        print(f"heritability {heritability}, {way}: {took / (TRAITS * len(cells) / len(args.heritabilities)):.1f} core seconds a trait, two chains", flush=True)


if __name__ == "__main__":
    main()
