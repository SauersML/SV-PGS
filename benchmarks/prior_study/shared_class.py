"""What can the traits of one cohort tell each other about a class of variants? Exact learning, so that nothing else is in the comparison.

``TRAITS`` traits of the same people have effects drawn independently, in one of four ``WORLDS``. A trait has its own share of records with
an effect. Its class, some of the region's structural variants, has a distance from its other records: in the log odds of an effect, and in
the log variance of one. The ways to learn it:

- ``together``: the distance is 0, one prior for all of a trait's records.
- ``own``: every trait learns the distance alone, and any is possible: normal around 0 with standard deviation ``ANY``.
- ``of_1``, ``of_5``, ``of_15``, ``of_60``: so many traits learn it together. A trait's distance is normal around a middle, and the middle
  around 0, each with a standard deviation that is learned too: one of ``WIDTHS``, as likely before. So a trait keeps what is its own.
- ``odd_15``: the same, but a trait may also be odd. Its distance is then normal around 0 with standard deviation 1, whatever the others do.
  The share of odd traits is learned, and any share is as likely before.
- ``all_15``, ``all_60``: the traits also share how many of their other records have an effect, in the same form: a middle and a spread. Both
  together are what ``benchmarks.averages.join_laws`` shares. How large a trait's effects are always stays its own.
- ``given``: the distance is known, and nothing else. The trait still has to learn its other two numbers.
- ``best``: the whole true prior is known. No way can bring more.

Every trait is in every size of group, so all of them are compared on the same traits. All ways know how the variance falls with the frequency,
and begin with the package's prior for a trait's two numbers (``effect_law.PRIOR_SPREAD``).

    python -m benchmarks.prior_study.shared_class --cohort COHORT --heritabilities 0.005 --cohorts 0 --out traits.tsv
"""
from __future__ import annotations

import argparse
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import NamedTuple

import numba
import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.judge import accuracy_beyond
from benchmarks.prior_study.arms import Cohort
from benchmarks.prior_study.ceiling import ALL_GIVEN, CAUSAL, _change, conditional_terms, linked, posterior_mean, sweep_once
from benchmarks.prior_study.shared_class_tables import COLUMNS, GROUPS, TOLD, TRAITS, WAYS
from benchmarks.prior_study.tagging import SV, all_counts, products
from benchmarks.prior_study.traits import ALPHA, STUDY_SEED
from benchmarks.summarize import table_text
from sv_pgs.effect_law import PRIOR_SPREAD

WORLDS = {"same": ("apart",), "wider": ("wider",), "half": ("apart", "alike"), "none": ("alike",)}
"""What the class is in the traits in turn: it differs in every trait, in every second one, or in none."""
DISTANCE = np.log([11.0, 10.0])
"""Of a class that differs, in the middle of the traits: where 1% of the other records have an effect, a tenth of the class has one, with ten times the variance."""
BETWEEN = {"apart": np.array([0.4, 0.3]), "wider": np.array([0.8, 0.6]), "alike": None}
"""The traits' standard deviation around it, in the log odds and in the log variance: together .5 and 1 in the log of the class's enrichment. Assumed: for structural variants nobody has measured it."""
SHARES = 0.0018, 0.056
"""Between these lies the share of a trait's other records with an effect, evenly in its logarithm. The log odds then have a standard deviation of .99,
as between 44 real traits once the estimates' own errors are taken out (Zeng et al. 2021, Nat Commun 12:1164, supplementary tables 1 and 2)."""
CENTRE, ODDS_SPREAD, SIZE_SPREAD = float(np.log(CAUSAL / (1.0 - CAUSAL))), float(PRIOR_SPREAD[0]), float(PRIOR_SPREAD[1])
"""A trait's own prior: the log odds of an effect are normal around ``CENTRE``, the log variance of one around ``LEVEL``."""
LEVEL = 10.0
"""An effect of this variance explains on average so many times what the noise leaves of one."""
WIDTHS = np.array([0.1, 0.3, 1.0, 3.0])
"""How far traits may lie apart. At the first they are as good as one, and at the last a share or a variance 20 times another's is nothing unusual."""
ANY, HELD = 3.0, np.inf
FAR = np.array([[CENTRE, -3.0], [3.75, 0.0]])
"""Where every second chain begins: with many small effects, and three tenths of the class acting. The first begins with few large ones and the
class like the others: chains that begin at one end alone can agree because none of them has left."""
STEPS = 10
"""How often ``learn`` moves every number in a sweep. It needs only the classes' sums, so this costs nothing beside the sweep."""


@numba.njit(cache=True, nogil=True)
def told(sums, odds, size) -> float:
    """What effects say of their log odds and log variance: of ``sums[0]`` records ``sums[1]`` have one, and the squares add up to ``sums[2]``."""
    return sums[1] * (odds - 0.5 * size) - sums[0] * np.logaddexp(0.0, odds) - 0.5 * sums[2] * np.exp(-size)


@numba.njit(cache=True, nogil=True)
def told_both(place, sums) -> float:
    """The same of a trait's numbers: ``place[0]`` the other records' log odds and log variance, ``place[1]`` the class's distance from them."""
    return told(sums[0], place[0, 0], place[0, 1]) + told(sums[1], place[0, 0] + place[1, 0], place[0, 1] + place[1, 1])


@numba.njit(cache=True, nogil=True)
def of_a_trait(place, sums, middle, spread, odd) -> float:
    """The log density of a trait's numbers given its effects. ``middle`` and ``spread`` say where the traits lie, first in the other records' log odds, then in the distance."""
    before = -0.5 * ((place[0, 0] - middle[0, 0]) / spread[0]) ** 2 - 0.5 * (place[0, 1] / SIZE_SPREAD) ** 2
    for part in range(2):
        before -= 0.5 * (place[1, part] ** 2 if odd else ((place[1, part] - middle[1, part]) / spread[1]) ** 2)
    return before + told_both(place, sums)


@numba.njit(cache=True, nogil=True)
def learn(place, sums, middle, spread, reach, odd, shape, column, mixed) -> None:
    """Moves in place all numbers of the prior by steps that keep their law given the effects. ``reach`` is the middles' own standard deviation.
    The traits share the other records' log odds if ``shape``, and the distance if ``column``. ``odd`` says which traits don't follow its
    middle; without ``mixed`` none ever is. Where ``spread[1]`` is infinite the distances are given and stay."""
    for _step in range(STEPS):
        for t in range(len(place)):
            now, near = of_a_trait(place[t], sums[t], middle, spread, odd[t]), 1.0 if odd[t] else spread[1]
            for move in range(3 if np.isfinite(near) else 1):  # both at one distance, the others alone, the class alone
                effects = sums[t, 0, 1] * (move != 2) + sums[t, 1, 1] * (move != 1)
                for part in range(2):
                    sharp = 1.0 + effects + (move > 0) / near**2 + (move != 2) * (part == 0) / spread[0] ** 2
                    step = 2.4 / np.sqrt(sharp) * np.random.standard_normal()
                    others, own = place[t, 0, part], place[t, 1, part]
                    if move != 2:
                        place[t, 0, part] += step
                    if move > 0:
                        place[t, 1, part] += step if move == 2 else -step
                    then = of_a_trait(place[t], sums[t], middle, spread, odd[t])
                    if np.log(np.random.random()) < then - now:
                        now = then
                    else:
                        place[t, 0, part], place[t, 1, part] = others, own
        if shape:
            everyone = np.arange(len(place))
            middle[0, 0] = _new_middle(place, sums, everyone, 0, 0, spread[0], CENTRE, reach[0])
            spread[0] = _new_spread(place, sums, everyone, 0, 1, middle[0], spread[0])
        if column:
            for t in range(len(place) if mixed else 0):
                # To the other side where the trait is, and then with a new distance from there: a narrow side is hardly ever entered by chance.
                _change_side(place, sums, middle[1], spread[1], odd, t, False)
                _change_side(place, sums, middle[1], spread[1], odd, t, True)
            crowd = np.flatnonzero(~odd)
            for part in range(2):
                middle[1, part] = _new_middle(place, sums, crowd, 1, part, spread[1], 0.0, reach[1])
            spread[1] = _new_spread(place, sums, crowd, 1, 2, middle[1], spread[1])
            reach[1] = _drawn_width(np.sum(middle[1] ** 2), 2)


@numba.njit(cache=True, nogil=True)
def _new_middle(place, sums, who, row, part, spread, centre, reach) -> float:
    """The middle of the traits ``who`` in the number ``place[:, row, part]``: drawn given them, and then moved with all of them, for where they lie close around it, it can't leave them behind."""
    total, sharp, effects = centre / reach**2, who.size / spread**2 + 1.0 / reach**2, 0.0
    for t in who:
        total += place[t, row, part] / spread**2
        effects += sums[t, 0, 1] * (row == 0) + sums[t, 1, 1]
    middle = total / sharp + np.random.standard_normal() / np.sqrt(sharp)
    step = 2.4 / np.sqrt(1.0 + effects + 1.0 / reach**2) * np.random.standard_normal()
    change = -0.5 * ((middle + step - centre) ** 2 - (middle - centre) ** 2) / reach**2
    for t in who:
        change -= told_both(place[t], sums[t])
        place[t, row, part] += step
        change += told_both(place[t], sums[t])
    if np.log(np.random.random()) < change:
        return middle + step
    for t in who:
        place[t, row, part] -= step
    return middle


@numba.njit(cache=True, nogil=True)
def _new_spread(place, sums, who, row, parts, middle, spread) -> float:
    """The spread of the traits ``who`` around the ``middle`` of a row's first ``parts`` numbers: drawn given them, and then moved with them, each at as many spreads from the middle as before."""
    squares, change = 0.0, 0.0
    for t in who:
        for part in range(parts):
            squares += (place[t, row, part] - middle[part]) ** 2
    spread = _drawn_width(squares, parts * who.size)
    other = WIDTHS[np.random.randint(WIDTHS.size)]
    for t in who:
        change -= told_both(place[t], sums[t])
        for part in range(parts):
            place[t, row, part] = middle[part] + (place[t, row, part] - middle[part]) * other / spread
        change += told_both(place[t], sums[t])
    if np.log(np.random.random()) < change:
        return other
    for t in who:
        for part in range(parts):
            place[t, row, part] = middle[part] + (place[t, row, part] - middle[part]) * spread / other
    return spread


@numba.njit(cache=True, nogil=True)
def _change_side(place, sums, middle, spread, odd, t, anew) -> None:
    """Trait ``t`` may become odd, or stop being so: where it is, or ``anew`` with a distance drawn from the other side. The share of odd traits is integrated out."""
    others = np.count_nonzero(odd) - (1 if odd[t] else 0)
    change = np.log(1.0 + others) - np.log(float(odd.size - others))
    here, there = place[t, 0] + place[t, 1], place[t, 1].copy()
    if anew:
        there = np.random.standard_normal(2) * (spread if odd[t] else 1.0) + (middle if odd[t] else np.zeros(2))
        gain = told(sums[t, 1], place[t, 0, 0] + there[0], place[t, 0, 1] + there[1]) - told(sums[t, 1], here[0], here[1])
    else:
        gain = -0.5 * np.sum(there**2) + 0.5 * np.sum((there - middle) ** 2) / spread**2 + 2.0 * np.log(spread)
        gain = -gain if odd[t] else gain
    if np.log(np.random.random()) < gain + (-change if odd[t] else change):
        place[t, 1], odd[t] = there, not odd[t]


@numba.njit(cache=True, nogil=True)
def _drawn_width(squares, count) -> float:
    """One of ``WIDTHS``, given ``count`` normal numbers whose squares add up to ``squares``."""
    weight = -count * np.log(WIDTHS) - 0.5 * squares / WIDTHS**2
    weight = np.cumsum(np.exp(weight - weight.max()))
    return WIDTHS[min(np.searchsorted(weight, np.random.random() * weight[-1]), WIDTHS.size - 1)]


@numba.njit(cache=True, nogil=True)
def rescale(beta, field, score, gram, noise, group, place, middle, spread, odd, alone) -> None:
    """Moves a trait's log variance and its effects with it, all of them or the class's ``alone``. Given the effects the log variance can hardly
    move, but the data of a weak trait say little about it: this step only asks them. ``field`` is the score less what the effects explain, and
    changes by what each effect adds: scaling the difference of the two as a whole would scale its rounding error too, which nothing ever takes back."""
    step = np.random.standard_normal() * np.exp(np.random.uniform(-2.0, 1.5))
    more, acting, pull, square = np.exp(0.5 * step) - 1.0, np.flatnonzero(beta), 0.0, 0.0
    if alone:
        acting = acting[group[acting] == 1]
    for j in acting:
        pull += beta[j] * field[j]
        if alone:
            for k in acting:
                square += beta[j] * gram[j, k] * beta[k]
        else:
            square += beta[j] * (score[j] - field[j])
    row, around, width = 0, 0.0, SIZE_SPREAD
    if alone:
        row, around, width = 1, 0.0 if odd else middle[1, 1], 1.0 if odd else spread[1]
    now = place[row, 1]
    change = -0.5 * ((now + step - around) ** 2 - (now - around) ** 2) / width**2
    if np.log(np.random.random()) >= change + (more * pull - 0.5 * more * more * square) / noise:
        return
    place[row, 1] = now + step
    for j in acting:
        _change(field, gram[j], more * beta[j])
        beta[j] *= 1.0 + more


@numba.njit(cache=True, nogil=True)
def shared_mean(gram, scores, noise, level, group, start, wide, shape, column, mixed, starts, partners, burn, sweeps, seed):
    """[traits, records] every effect's posterior mean, [traits, 2, 2] the mean of ``told_both``'s numbers, and each trait's chance to be odd.
    ``start`` [traits, 2, 2] is where the numbers begin, and ``wide`` the distance's spread, which stays unless ``column``; for the rest see ``learn``."""
    np.random.seed(seed)
    traits, records = scores.shape
    beta, which, field, tally = np.zeros((traits, records)), np.zeros((traits, records), dtype=np.int64), scores.copy(), np.zeros((traits, 3, records))
    conditional, offset, causal, variance = np.zeros((traits, 1, records)), np.full((traits, 1, records), -np.inf), np.empty(records), np.empty(records)
    place, sums, middle, spread, reach = start.copy(), np.zeros((traits, 2, 3)), np.array([[CENTRE, 0.0], [0.0, 0.0]]), np.array([ODDS_SPREAD, wide]), np.array([ODDS_SPREAD, 1.0])
    learned, odd, chance = np.zeros((traits, 2, 2)), np.zeros(traits, dtype=np.bool_), np.zeros(traits)
    room = int(np.diff(starts).max())
    here, there = np.empty(room), np.empty(room)
    for sweep in range(-1, burn + sweeps):
        for t in range(traits if sweep >= 0 else 0):
            sweep_once(field[t], gram, noise, offset[t], conditional[t], beta[t], which[t], starts, partners, here, there, tally[t], sweep >= burn)
            for _again in range(2):
                rescale(beta[t], field[t], scores[t], gram, noise, group, place[t], middle, spread, odd[t], False)
                if np.isfinite(wide):
                    rescale(beta[t], field[t], scores[t], gram, noise, group, place[t], middle, spread, odd[t], True)
            sums[t] = 0.0
            for j in range(records):
                if level[j] > 0.0:
                    sums[t, group[j], 0] += 1.0
                    if beta[t, j] != 0.0:
                        sums[t, group[j], 1] += 1.0
                        sums[t, group[j], 2] += beta[t, j] ** 2 / level[j]
        if sweep >= 0:
            learn(place, sums, middle, spread, reach, odd, shape, column, mixed)
        for t in range(traits):
            both = np.array([[place[t, 0, 0], place[t, 0, 1]], [place[t, 0, 0] + place[t, 1, 0], place[t, 0, 1] + place[t, 1, 1]]])
            share, times = np.minimum(1.0 / (1.0 + np.exp(-both[:, 0])), 1.0 - 1e-12), np.exp(both[:, 1])
            for j in range(records):
                causal[j], variance[j] = share[group[j]], times[group[j]] * level[j]
            conditional_terms(gram, noise, causal, variance, conditional[t, 0], offset[t, 0])
        if sweep >= burn:
            learned += place
            chance += odd
    for t in range(traits):
        rest = scores[t].copy()
        for j in np.flatnonzero(beta[t]):
            _change(rest, gram[j], beta[t, j])
        for j in range(records):
            if not abs(rest[j] - field[t, j]) <= 1e-3 * np.sqrt(noise * gram[j, j]) + 1e-9:
                raise FloatingPointError("the field no longer belongs to the effects")
    return tally[:, 0] / sweeps, learned / sweeps, chance / sweeps


def drawn(world: str, size: int, cohort: int, structural: np.ndarray, spread: np.ndarray, frequency: np.ndarray, heritability: float) -> dict[str, np.ndarray]:
    """A cohort's traits: ``causal``, ``variance`` and ``effects`` are [traits, records]. All have the same class, and a trait has the same share and the same chances in every setting."""
    members = np.zeros(frequency.size, dtype=np.int64)
    members[np.random.default_rng([STUDY_SEED, 7_200, cohort]).permutation(np.flatnonzero(structural & (spread > 0)))[:size]] = 1
    fall, kinds = np.exp(ALPHA * np.log(2.0 * frequency * (1.0 - frequency))), WORLDS[world]
    causal, variance, effects = (np.empty((TRAITS, frequency.size)) for _array in range(3))
    around, odds = np.random.default_rng([STUDY_SEED, 7_203, cohort]).standard_normal((TRAITS, 2)), np.empty(TRAITS)
    between = [BETWEEN[kinds[t % len(kinds)]] for t in range(TRAITS)]
    distance = np.array([np.zeros(2) if one is None else DISTANCE + one * by for one, by in zip(between, around)])
    for t in range(TRAITS):
        rng = np.random.default_rng([STUDY_SEED, 7_201, cohort, t])
        share = np.exp(rng.uniform(*np.log(SHARES)))
        odds[t] = np.log(share / (1.0 - share))
        causal[t], variance[t] = 1.0 / (1.0 + np.exp(-odds[t] - members * distance[t, 0])), fall * np.exp(members * distance[t, 1])
        variance[t] *= heritability / np.sum(causal[t] * variance[t] * spread)
        effects[t] = np.where(rng.random(frequency.size) < causal[t], rng.standard_normal(frequency.size) * np.sqrt(variance[t]), 0.0)
    return {"group": members, "causal": causal, "variance": variance, "effects": effects, "distance": distance, "odds": odds}


class Setting(NamedTuple):
    heritability: float
    cohort: int
    size: int
    world: str


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heritabilities", type=float, nargs="+", required=True)
    parser.add_argument("--cohorts", type=int, nargs="+", required=True, help="numbers of the draws of a class and its traits")
    parser.add_argument("--worlds", nargs="+", choices=WORLDS, default=["same", "half", "none"])
    parser.add_argument("--sizes", type=int, nargs="+", default=[11, 44, 176])
    parser.add_argument("--people", type=int, default=10_000)
    parser.add_argument("--sweeps", type=int, default=1_500)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    cohort = Cohort.open(args.cohort, "truth", args.people)
    counts, structural, frequency = all_counts(cohort), cohort.variants["cls"] == SV, cohort.table["frequency"]
    trained, held = counts[:, cohort.training], counts[:, cohort.test].astype(np.float32)
    covariates, burn = cohort.covariates[cohort.test], args.sweeps // 5
    cells = [Setting(heritability, number, size, world) for heritability in args.heritabilities for number in args.cohorts for size in args.sizes for world in args.worlds]
    drawings = [drawn(cell.world, cell.size, cell.cohort, structural, trained.var(axis=1), frequency, cell.heritability) for cell in cells]
    rest = np.concatenate([[np.sqrt(1.0 - cell.heritability) * np.random.default_rng([STUDY_SEED, 7_202, cell.cohort, t]).standard_normal(args.people) for t in range(TRAITS)] for cell in cells])
    effects = np.concatenate([drawing["effects"] for drawing in drawings]).astype(np.float32)
    gram, scores = products(trained, effects @ trained.astype(np.float32) + rest, cohort.covariates[cohort.training])
    single, places = gram.astype(np.float32), linked(gram)
    fall = np.where(np.diag(gram) > 0, np.exp(ALPHA * np.log(2.0 * frequency * (1.0 - frequency))), 0.0)
    print(f"{args.people} people, {len(gram)} records, {len(effects)} traits: products done", flush=True)

    def chains(at: int, way: str, first: int, count: int) -> tuple[list[np.ndarray], np.ndarray]:
        """The two chains' scores in the held-out people, and of each trait what was learned: its two numbers, the distance, its chance to be odd."""
        noise, drawing, members = 1.0 - cells[at].heritability, drawings[at], slice(first, first + count)
        level = fall * LEVEL * noise / np.mean((fall * np.diag(gram))[fall > 0])
        score, shown, found = np.ascontiguousarray(scores[:, TRAITS * at + first : TRAITS * at + first + count].T), [], []
        for far in (False, True):
            seed = 100_000 * cells[at].cohort + 1_000 * first + 10 * cells[at].size + far
            if way == "best":
                mean = posterior_mean(single, score[0], noise, drawing["causal"][first], drawing["variance"][first], *places, burn, args.sweeps, seed, ALL_GIVEN)[0][None]
            else:
                start = np.tile(FAR if far else np.array([[CENTRE, 0.0], [0.0, 0.0]]), (count, 1, 1))
                if way in ("together", "given"):
                    start[:, 1] = drawing["distance"][members] if way == "given" else 0.0
                wide = {"together": HELD, "given": HELD, "own": ANY}.get(way, 1.0)
                mean, learned, odd = shared_mean(single, score, noise, level, drawing["group"], start, wide, way.startswith("all"), way in GROUPS, way.startswith("odd"), *places, burn, args.sweeps, seed)
                found.append(np.column_stack([learned.reshape(count, 4), odd]))
            shown.append(mean.astype(np.float32) @ held)
        return shown, np.mean(found, axis=0) if found else np.full((count, 5), np.nan)

    def judged(at: int, way: str, first: int, count: int) -> tuple[int, str, int, list[dict], float]:
        started, (shown, found) = time.perf_counter(), chains(at, way, first, count)
        true, rows = effects[TRAITS * at + first : TRAITS * at + first + count] @ held, []
        for t in range(count):
            near, far = (chain[t].astype(np.float64) for chain in shown)
            r2 = [accuracy_beyond(covariates, true[t].astype(np.float64), score)[0] for score in (0.5 * (near + far), near, far)]
            rows.append({way: r2[0], f"{way}_far_less_near": r2[2] - r2[1]} | {f"{way}_{name}": value for name, value in zip((*TOLD, "chance"), found[t])})
        return at, way, first, rows, time.perf_counter() - started

    tasks = [(at, way, first, count) for at in range(len(cells)) for way, count in sorted(({way: 1 for way in WAYS} | GROUPS).items(), key=lambda item: -item[1]) for first in range(0, TRAITS, count)]
    left, seconds, table = Counter(task[0] for task in tasks), Counter(), [[{} for _t in range(TRAITS)] for _cell in cells]
    with threadpool_limits(1), ThreadPoolExecutor(args.workers) as pool, open(args.out, "a") as out:
        for done in as_completed([pool.submit(judged, *task) for task in tasks]):
            at, way, first, rows, took = done.result()
            for t, row in enumerate(rows, first):
                table[at][t] |= row
            seconds[cells[at].heritability, way] += took
            left[at] -= 1
            if left[at] == 0:  # a setting is written whole or not at all
                cell, drawing, whole = cells[at], drawings[at], effects[TRAITS * at : TRAITS * (at + 1)]
                inside, kinds = whole * (drawing["group"] == 1), WORLDS[cell.world]
                part = np.var(inside @ held, axis=1) / np.maximum(np.var(whole @ held, axis=1), 1e-300)
                known = [{**cell._asdict(), "people": args.people, "trait": t, "kind": kinds[t % len(kinds)], "true_odds": float(drawing["odds"][t]), "true_distance_odds": float(drawing["distance"][t, 0]), "true_distance_size": float(drawing["distance"][t, 1]),
                          "with_effect": int(np.count_nonzero(inside[t])), "class_part": float(part[t])} for t in range(TRAITS)]
                text = table_text(COLUMNS, [{**one, **{name: float(value) for name, value in row.items()}} for one, row in zip(known, table[at])])
                print(text if out.tell() == 0 else text.split("\n", 1)[1], file=out, end="", flush=True)
                table[at] = []
                print(f"{cell} done", flush=True)
    for (heritability, way), took in sorted(seconds.items()):
        print(f"heritability {heritability}, {way}: {took / (TRAITS * len(cells) / len(args.heritabilities)):.1f} core seconds a trait, two chains", flush=True)


if __name__ == "__main__":
    main()
