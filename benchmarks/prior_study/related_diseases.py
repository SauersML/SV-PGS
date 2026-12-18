"""What does a rare disease gain from a common relative? The page is benchmarks/results/related_diseases.

A hundred made-up diseases on the same real mosaics. Relatives have effects at the same records, with a correlation; who is
related, and what else makes diseases occur together, is the scenario's. The steps:

    python -m benchmarks.prior_study.related_diseases part --cohort COHORT --parts OUT --seeds 0
    python -m benchmarks.prior_study.related_diseases join --parts OUT --out fits.tsv
    python -m benchmarks.prior_study.related_diseases cost

``part`` simulates and fits one sixtieth of a genome. ``forecast`` says what a larger genome would give. ``join`` learns from all parts who is related and adds up the finished
effects of the relatives (``combined``). It needs a few matrices of diseases x diseases from every part and no genotypes. ``cost``
times what that adds to separate fits, on random numbers of a real study's size.
"""

from __future__ import annotations

import argparse
import platform
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numba
import numpy as np

from benchmarks.prior_study.traits import ALPHA
from benchmarks.summarize import FITS, table_text
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.related_traits import odds_per_liability

SEED = 20261216
HERITABILITY = 0.008
SWEEPS, BURN = 2000, 300
COPIES = 10
"""One region is far too small for a genome, so a genome is so many copies of it: in each the people are shuffled within their ancestry group, which leaves the LD as it is and makes the copies independent."""
PLACE_RECORDS = 100
ACTIVE, CAUSAL_PER_PLACE = 0.1, 2.0
"""A place of so many neighbouring records is active in a disease with this probability, and then holds so many effects on average."""
SV_OFTEN, SV_LARGE = 3.0, 2.0
"""An SV is causal so many times as often as another record of its place, with so many times the variance."""
GROUPS = 10
CASES = (50, 200, 500, 2000)
PER_CASES = 10
OTHERS = (0.01, 0.3)
"""The remaining diseases' shares of cases, evenly spread on the log scale."""
DISEASES = 100
RARE = PER_CASES * len(CASES)


class Region:
    """The cohort's records without what the ancestry groups explain, and their LD."""

    def __init__(self, root: Path) -> None:
        samples = np.load(root / "samples.npz")
        codes = np.load(root / "observed_truth.npy", mmap_mode="r")
        records = len(codes) // PLACE_RECORDS * PLACE_RECORDS
        self.group, self.test = samples["group"].astype(np.int64), samples["is_test"].astype(bool)
        self.genotypes = np.empty((self.group.size, records), dtype=np.float32)
        for first in range(0, records, 1000):
            self.genotypes[:, first : first + 1000] = np.asarray(codes[first : first + 1000]).T.astype(np.float32) / CODES_PER_DOSAGE
        frequency = self.genotypes[~self.test].mean(axis=0) / 2.0
        for group in np.unique(self.group):
            members = self.group == group
            self.genotypes[members] -= self.genotypes[members & ~self.test].mean(axis=0)
        self.training = self.genotypes[~self.test]
        self.gram = self.training.T @ self.training
        self.places = records // PLACE_RECORDS
        self.place = np.arange(records) // PLACE_RECORDS
        structural = np.load(root / "variants.npz")["cls"][:records] == 3
        often = np.where(structural, SV_OFTEN, 1.0)
        self.share = CAUSAL_PER_PLACE * often / np.bincount(self.place, often)[self.place]
        """How often a record of an active place has an effect."""
        self.variance = np.where(structural, SV_LARGE, 1.0) * np.maximum(2.0 * frequency * (1.0 - frequency), 1e-6) ** ALPHA
        self.variance /= COPIES * ACTIVE * np.sum(self.share * self.variance * np.diag(self.gram) / len(self.training))
        """An effect's variance per allele, for a heritability of 1 over all copies."""

    def shuffled(self, rng: np.random.Generator) -> np.ndarray:
        """Whose genotypes each row holds in one copy: the people of the same ancestry group and side in another order."""
        order = np.empty(self.group.size, dtype=np.int64)
        for group in np.unique(self.group):
            for side in (False, True):
                members = np.flatnonzero((self.group == group) & (self.test == side))
                order[members] = rng.permutation(members)
        return order

    def within_groups(self, values: np.ndarray, chosen: np.ndarray) -> np.ndarray:
        """``values`` [chosen people, columns] less their ancestry group's mean."""
        result = values.astype(np.float64)
        for group in np.unique(self.group):
            members = self.group[chosen] == group
            result[members] -= result[members].mean(axis=0)
        return result


@dataclass(frozen=True)
class Scenario:
    """``related`` and ``together`` [DISEASES] number the diseases' families and the groups that occur together. Within a family
    effects have the ``correlation``; within a group the part ``common`` of the rest of the liability is the same."""

    related: np.ndarray
    correlation: float
    together: np.ndarray
    common: float


def scenarios() -> dict[str, Scenario]:
    alone, tens = np.arange(DISEASES), np.arange(DISEASES) % GROUPS
    # The rare disease number i of its kind k gets the common disease 6 i + k: every kind has relatives of all sizes.
    pairs = np.arange(DISEASES)
    for rare in range(RARE):
        pairs[RARE + 6 * (rare % PER_CASES) + rare // PER_CASES] = rare
    return {
        "apart": Scenario(alone, 0.0, tens, 0.3), "apart_together": Scenario(alone, 0.0, tens, 0.8),
        "pair": Scenario(pairs, 0.5, pairs, 0.3), "pair_weak": Scenario(pairs, 0.25, pairs, 0.3),
        "group": Scenario(tens, 0.5, tens, 0.3), "group_together": Scenario(tens, 0.5, tens, 0.8),
    }


def case_counts() -> np.ndarray:
    """Cases among 100,000 people: ten diseases of each rare kind, then the others from few to many."""
    others = np.exp(np.linspace(*np.log(OTHERS), DISEASES - RARE))
    return np.concatenate([np.repeat(CASES, PER_CASES), np.rint(100_000 * others).astype(np.int64)])


@numba.njit(cache=True, fastmath={"reassoc", "contract"})
def _move(left, row, step):
    for i in range(left.size):
        left[i] -= step * row[i]


@numba.njit(parallel=True, cache=True, fastmath={"reassoc", "contract"})
def _sample(gram, score, first, curvature, share, variance, centre, sweeps, burn, seed):
    copies, columns, records = score.shape
    families = first.size - 1
    mean, square, chance_sum = np.zeros(score.shape), np.zeros(score.shape), np.zeros((copies, families, records))
    for task in numba.prange(copies * families):
        copy, family = task // families, task % families
        np.random.seed(seed + task)
        begin, width = first[family], first[family + 1] - first[family]
        left = score[copy, begin : begin + width].copy()
        effect, moved = np.zeros((width, records)), np.empty(width)
        shrunk, prior = np.empty((width, records)), np.empty(records)
        for j in range(records):
            prior[j] = np.log(share[family, j] / (1.0 - share[family, j])) if share[family, j] > 0.0 else -np.inf
            for i in range(width):
                shrunk[i, j] = variance[j] / (1.0 + variance[j] * curvature[begin + i] * gram[j, j])
                prior[j] += 0.5 * np.log(shrunk[i, j] / variance[j]) - 0.5 * centre[j] ** 2 / variance[j]
        for sweep in range(sweeps + burn):
            for j in range(records):
                if prior[j] == -np.inf:
                    continue
                odds = prior[j]
                for i in range(width):
                    moved[i] = left[i, j] + curvature[begin + i] * gram[j, j] * effect[i, j] + centre[j] / variance[j]
                    odds += 0.5 * moved[i] * moved[i] * shrunk[i, j]
                chance = 1.0 / (1.0 + np.exp(-odds)) if odds > -40.0 else 0.0
                enters = np.random.random() < chance
                if sweep >= burn:
                    chance_sum[copy, family, j] += chance
                for i in range(width):
                    value = moved[i] * shrunk[i, j]
                    if sweep >= burn:
                        mean[copy, begin + i, j] += chance * value
                        square[copy, begin + i, j] += chance * (value * value + shrunk[i, j])
                    drawn = value + np.sqrt(shrunk[i, j]) * np.random.standard_normal() if enters else 0.0
                    if drawn != effect[i, j]:
                        _move(left[i], gram[j], np.float32(curvature[begin + i] * (drawn - effect[i, j])))
                        effect[i, j] = drawn
    return mean / sweeps, square / sweeps, chance_sum / sweeps


def posterior(gram: np.ndarray, score: np.ndarray, families: np.ndarray, errors: np.ndarray, effects: np.ndarray, curvature: np.ndarray,
              share: np.ndarray, variance: np.ndarray, seed: int, sweeps: int = SWEEPS, burn: int = BURN) -> np.ndarray:
    """E b [copies, diseases, records] from ``score`` [copies, records, diseases], every family of diseases by itself.

    A family has effects at a record with probability ``share`` [records], then N(0, ``variance`` [records] x ``effects``
    [diseases, diseases]). The score is gram x b x ``curvature`` plus chance errors of covariance gram x ``errors``. T solves
    T' effects^-1 T = 1 and T' K errors^-1 K T = diagonal: b = T z, and the entries of z share nothing but whether they are 0."""
    labels = np.unique(families)
    members = [np.flatnonzero(families == label) for label in labels]
    first = np.concatenate([[0], np.cumsum([len(own) for own in members])])
    turned, precision, turns = np.empty((score.shape[0], score.shape[2], score.shape[1]), dtype=np.float32), np.empty(score.shape[2]), []
    for own, begin in zip(members, first):
        there = np.ix_(own, own)
        root, weight = np.linalg.cholesky(effects[there]), np.linalg.solve(errors[there], np.diag(curvature[own]))
        values, vectors = np.linalg.eigh(root.T @ (curvature[own][:, None] * weight) @ root)
        turn = root @ vectors
        turned[:, begin : begin + len(own)] = np.swapaxes(score[:, :, own] @ (weight @ turn), 1, 2)
        precision[begin : begin + len(own)] = values
        turns.append(turn)
    means = _sample(gram, turned, first, precision, np.repeat(share[None], len(labels), axis=0), variance, np.zeros(len(variance)), sweeps, burn, seed)[0]
    result = np.empty(means.shape)
    for own, begin, turn in zip(members, first, turns):
        result[:, own] = np.einsum("de,cej->cdj", turn, means[:, begin : begin + len(own)])
    return result


@dataclass(frozen=True)
class Study:
    """The people's yes or no as the fits see it: ``score`` [copies, records, diseases] = gram x effects x ``curvature`` plus chance errors of
    covariance gram x ``errors``. ``orders`` says whose genotypes each copy holds; ``genetic`` [people, diseases] is the truth."""

    score: np.ndarray
    errors: np.ndarray
    correlation: np.ndarray
    genetic: np.ndarray
    orders: list[np.ndarray]


Rest = Callable[[np.random.Generator, int], np.ndarray]
"""Draws the rest of the liability [people, diseases], of variance 1, for so many people."""


def in_groups(together: np.ndarray, common: float) -> Rest:
    """Diseases with the same number in ``together`` have the part ``common`` of the rest in common."""
    def draw(rng: np.random.Generator, people: int) -> np.ndarray:
        return np.sqrt(common) * rng.standard_normal((people, len(together)))[:, together] + np.sqrt(1.0 - common) * rng.standard_normal((people, len(together)))
    return draw


def observed(region: Region, effects: np.ndarray, share: np.ndarray, rest: Rest, rng: np.random.Generator) -> Study:
    """Who falls ill, from ``effects`` [copies, records, diseases] on the liability; the most liable ``share`` of the people do."""
    people, diseases = region.group.size, len(share)
    training, curvature = np.flatnonzero(~region.test), share * (1.0 - share)
    genetic, orders = np.zeros((people, diseases), dtype=np.float32), [region.shuffled(rng) for _copy in effects]
    for order, copy in zip(orders, effects):
        genetic[order] += region.genotypes @ copy.astype(np.float32)
    liability = genetic + np.sqrt(1.0 - HERITABILITY) * rest(rng, people)
    ill = np.zeros((people, diseases), dtype=np.float32)
    diagnosed = liability > np.array([np.quantile(column, 1.0 - cases) for column, cases in zip(liability.T, share)])
    ill[training] = region.within_groups(diagnosed[training], training)
    score = np.stack([region.training.T @ ill[order[training]] for order in orders])
    correlation = np.corrcoef(ill[training].T)
    return Study(score, correlation * np.sqrt(np.outer(curvature, curvature)), correlation, genetic, orders)


def scored(region: Region, study: Study, fitted: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """For every arm score'score and score'truth in the held-out people, from effects [copies, diseases, records] on the liability."""
    test = np.flatnonzero(region.test)
    truth, result = region.within_groups(study.genetic[test], test), {}
    for arm, means in fitted.items():
        scores = np.zeros((region.group.size, means.shape[1]), dtype=np.float32)
        for order, copy in zip(study.orders, means):
            scores[order[test]] += region.genotypes[test] @ copy.T.astype(np.float32)
        scores = region.within_groups(scores[test], test)
        result[f"{arm}_scores"], result[f"{arm}_truth"] = scores.T @ scores, scores.T @ truth
    return result | {"genetic": np.sum(truth**2, axis=0)}


def matrices(region: Region, study: Study, effects: np.ndarray, score: np.ndarray, errors: np.ndarray, slope: np.ndarray) -> dict[str, np.ndarray]:
    """What finished ``effects`` [copies, traits, records] say about each other, as matrices of traits x traits. They are on the liability
    scale, an effect being ``slope`` times as large on the scale of ``score``, whose chance errors have the covariance gram x ``errors``. ``covariance`` is
    that of the finished scores in training, b_d'G b_e; ``cross`` [e, d] is b_e'(score of d); ``overlap`` [e] is the variance of
    b_e'G b for the effects b of an unrelated disease."""
    products = [copy @ region.gram.astype(np.float64) for copy in effects]
    return scored(region, study, {"finished": effects}) | {
        "errors": errors, "slope": slope,
        "covariance": sum(product @ copy.T for product, copy in zip(products, effects)),
        "overlap": HERITABILITY * sum(product**2 @ (ACTIVE * region.share * region.variance) for product in products),
        "cross": sum(copy @ values for copy, values in zip(effects, score.astype(np.float64))) / slope,
    }


def simulated(region: Region, name: str, scenario: Scenario, seed: int) -> Study:
    rng = np.random.default_rng([SEED, list(scenarios()).index(name), seed])
    rho, shape = scenario.correlation, (COPIES, region.place.size, DISEASES)
    causal = rng.random(shape) < ACTIVE * region.share[None, :, None]
    common, own = rng.standard_normal((2, *shape))
    effects = np.where(causal[:, :, scenario.related], np.sqrt(rho) * common[:, :, scenario.related] + np.sqrt(1.0 - rho) * own, 0.0)
    effects *= np.sqrt(HERITABILITY * region.variance)[None, :, None]
    return observed(region, effects, case_counts() / 100_000, in_groups(scenario.together, scenario.common), rng)


def alone(region: Region, study: Study, share: np.ndarray, seed: int) -> np.ndarray:
    """Each disease by itself: the exact posterior mean of its effects [copies, diseases, records] on the liability."""
    slope = odds_per_liability(share)
    return posterior(region.gram, study.score, np.arange(len(share)), study.errors, HERITABILITY * np.diag(slope**2), share * (1.0 - share),
                     ACTIVE * region.share, region.variance, seed) / slope[:, None]


def part(region: Region, name: str, scenario: Scenario, seed: int) -> dict[str, np.ndarray]:
    """The first round of one part of the genome."""
    study, share, rho = simulated(region, name, scenario, seed), case_counts() / 100_000, scenario.correlation
    slope, result = odds_per_liability(share), {}
    if rho > 0.0:
        kin = np.where(np.equal.outer(scenario.related, scenario.related), rho, 0.0) + (1.0 - rho) * np.eye(DISEASES)
        told = posterior(region.gram, study.score, scenario.related, study.errors, HERITABILITY * kin * np.outer(slope, slope), share * (1.0 - share),
                         ACTIVE * region.share, region.variance, seed) / slope[:, None]
        result = scored(region, study, {"told": told})
    return result | matrices(region, study, alone(region, study, share, seed), study.score, study.errors, slope)


@dataclass(frozen=True)
class Pairs:
    """What finished effects say about every pair of traits, all [traits, traits] and on the liability scale. ``covariance`` b_d'G b_e is
    that of the finished scores. ``met`` [e, d] is b_e'G(true effects of d), measured with the precision ``information`` [d] / b_e'G b_e."""

    covariance: np.ndarray
    met: np.ndarray
    information: np.ndarray


def pairs(covariance: np.ndarray, cross: np.ndarray, overlap: np.ndarray, errors: np.ndarray, slope: np.ndarray) -> Pairs:
    """From the sums of ``matrices`` over the genome. The finished effects are posterior means, so that b_e'G(true effects of e) is b_e'G b_e
    on average. Then b_e's_e says how much chance error of e went into b_e, and the diseases' ``errors`` how much of that is in the
    score of d. Without it, b_e's_d is k_d b_e'G(true effects of d) plus noise: the chance error of d's score, and what the
    effects of an unrelated disease would give."""
    curvature, own = np.diag(errors), np.diag(covariance)
    chance = np.diag(cross) - curvature * own
    shared = errors / curvature[:, None] * slope[:, None] / slope[None, :]
    return Pairs(covariance, (cross - shared * chance[:, None]) / curvature[None, :], 1.0 / (1.0 / (curvature * slope**2) + np.mean(overlap / own)))


def combined(seen: Pairs, targets: int, asked: np.ndarray | None = None, sweeps: int = 4000, middle: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """The weights [targets, traits] that turn finished effects into better ones, and how likely each trait is a relative. The first
    ``targets`` of the traits are the diseases that a score is wanted for. ``asked`` [traits] says who may be a relative, by default everybody. Without ``middle`` the
    relatives' weights are spread around 0, as they were at first; ``reported_relations`` compares the two.

    The regression of d's true effects on all other b_e gives m, what the others say about d. b_d and m overlap, because the relatives' effects lie
    where d's own do and because of shared chance errors. The two are added with the weights that solve their normal
    equations; both are posterior means, so the right side is b_d'G b_d and m'G m."""
    own, count = np.diag(seen.covariance), len(seen.covariance)
    size = np.sqrt(own)
    unit = seen.covariance / np.outer(size, size)
    field = ((seen.met / size[:, None]) * seen.information).T[None, :targets]
    # The other traits stand for the variants: a few of them are relatives, with weights N(centre, square). All three numbers are learned from all targets;
    # the start counts as one relative with a weight of .5 for every target. Without the centre, many relatives that all say the same would each be
    # shrunk to 0, and their sum with them.
    often, centre, square, others = 1.0 / count, 0.0, 0.25, (1.0 - np.eye(targets, count)) * (1.0 if asked is None else asked)
    for step in range(30):
        last = step == 29
        mean, squares, chances = _sample(unit.astype(np.float32), field.astype(np.float32), np.arange(targets + 1), seen.information[:targets],
                                         often * others, square * own, centre * size, sweeps if last else 200, 100, SEED + step)
        found = chances[0].sum()
        often = (found + 1.0) / (others.sum() + count)
        total = np.sum(mean[0] / size)
        centre = total / (found + 1.0) if middle else 0.0
        square = (np.sum(squares[0] / own) - 2.0 * centre * total + centre**2 * found + 0.25) / (found + 1.0)
    said, mine = mean[0], own[:targets]
    strength, both = np.einsum("de,ef,df->d", said, unit, said), size[:targets] * np.einsum("de,de->d", unit[:targets], said)
    # b_d has already answered to all that its own data say along the others' scores, chance included, and m is the shrunken part of the same: their overlap is
    # too large by as much as m was shrunk. Otherwise a hundred unrelated traits would take from b_d what it knows in their directions.
    both *= strength / np.einsum("de,ed->d", said / size, seen.met[:, :targets])
    apart = 1.0 - both**2 / (mine * strength)
    weights = ((1.0 - both / strength) / apart)[:, None] * said / size
    weights[np.arange(targets), np.arange(targets)] = (1.0 - both / mine) / apart
    return weights, chances[0]


def correlations(seen: Pairs, most: int = 20, rounds: int = 600) -> np.ndarray:
    """The correlations of the diseases' true effects [diseases, diseases], from what finished scores say about each pair.

    For a rare disease a single pair is measured badly, but its relation to a hundred others has a pattern. So every disease gets a few numbers l ~ N(middle, spread), at most ``most``, and a
    pair's correlation is l_d'l_e. A few pairs are related beyond that pattern: their rest is N(0, ``square``), and that of the others 0. The posterior is by mean fields, with the middle, the spread, how
    many pairs have a rest and how large it is learned from all pairs: what the data don't show has a spread of 0."""
    own, count = np.diag(seen.covariance), len(seen.covariance)
    precision = seen.information[:, None] * own[None, :]
    measured = precision * (seen.met / own[:, None]).T
    # Both directions of a pair come from nearly the same data: the two together are no more precise than the better one.
    measured, precision = (measured + measured.T) / (precision + precision.T), np.maximum(precision, precision.T)
    np.fill_diagonal(measured, 0.0)
    apart, few = ~np.eye(count, dtype=bool), min(most, count - 1)
    signal = max(float(np.mean((measured**2 - 1.0 / precision)[apart])), 1e-4)
    values, vectors = np.linalg.eigh(measured * signal / (signal + 1.0 / precision))
    mean, cover = vectors[:, -few:] * np.sqrt(np.maximum(values[-few:], 1e-4)), np.repeat(0.01 * np.eye(few)[None], count, axis=0)
    weight, beyond, often, square = np.where(apart, precision, 0.0), np.zeros_like(measured), 1.0 / count, 0.25
    for _round in range(rounds):
        middle = mean.mean(axis=0)
        spread = ((mean - middle).T @ (mean - middle) + cover.sum(axis=0) + 1e-3 * np.eye(few)) / (count + 1)
        inner = np.linalg.inv(spread)
        for disease in range(count):
            cover[disease] = np.linalg.inv(inner + (mean * weight[disease][:, None]).T @ mean + np.einsum("e,eab->ab", weight[disease], cover))
            mean[disease] = cover[disease] @ (inner @ middle + (weight[disease] * (measured - beyond)[disease]) @ mean)
        given = mean @ mean.T
        doubt = np.einsum("da,eab,db->de", mean, cover, mean)
        exact = 1.0 / (1.0 / precision + doubt + doubt.T + np.einsum("dab,eab->de", cover, cover))
        left, passed = measured - given, square * exact / (1.0 + square * exact)
        odds = np.log(often / (1.0 - often)) + 0.5 * np.log1p(-passed) + 0.5 * exact * left**2 * passed
        chance = np.where(apart, 1.0 / (1.0 + np.exp(-np.clip(odds, -500.0, 500.0))), 0.0)
        beyond, found = chance * passed * left, chance.sum() / 2
        square = (np.sum(chance * ((passed * left) ** 2 + passed / exact)) / 2 + 0.25) / (found + 1.0)
        often = (found + 1.0) / (count * (count - 1) / 2 + count)
    return np.where(apart, np.clip(given + beyond, -0.99, 0.99), 1.0)


def rows_of(kinds: list[tuple[str, np.ndarray]], name: str, seed: int, arm: str, scores: np.ndarray, truth: np.ndarray, genetic: np.ndarray, commit: str) -> list[dict[str, object]]:
    """Mean r2 and slope for ``kinds`` of diseases, from each disease's score'score, score'truth and truth'truth."""
    return [{
        "scenario": name, "heritability": HERITABILITY, "seed": seed, "trained": "all", "people": 99_999, "records": COPIES * 10_000, "variants": "all",
        "method": arm, "scored": f"{cases} cases", "r2": float(np.mean((truth**2 / (scores * genetic))[members])),
        "slope": float(truth[members].sum() / scores[members].sum()), "diseases": int(members.sum()), "score_size": float(scores[members].sum()), "python": platform.python_version(), "commit": commit,
    } for cases, members in kinds]


def kinds_of_cases() -> list[tuple[str, np.ndarray]]:
    counts, rest = case_counts(), np.arange(DISEASES) >= RARE
    return [(str(cases), counts == cases) for cases in CASES] + [("1000 to 5000", rest & (counts < 5000)), ("5000 to 30000", rest & (counts >= 5000))]


def parts_of(folder: Path, name: str) -> dict[int, dict[str, np.ndarray]]:
    """Seed -> what ``part`` or a second round wrote."""
    return {int(path.stem.rsplit("_", 1)[1]): dict(np.load(path)) for path in sorted(folder.glob(f"{name}_[0-9]*.npz")) if path.stem.rsplit("_", 1)[0] == name}


def pairs_of(parts: Sequence[dict[str, np.ndarray]]) -> Pairs:
    sums = (sum(values[key] for values in parts) for key in ("covariance", "cross", "overlap"))
    return pairs(*sums, np.mean([values["errors"] for values in parts], axis=0), parts[0]["slope"])


def joined(folder: Path, name: str, related: np.ndarray, kinds: list[tuple[str, np.ndarray]], commit: str,
           further: Callable[[list[dict[str, np.ndarray]]], dict[str, np.ndarray]] = lambda _parts: {}) -> list[dict[str, object]]:
    """The rows of one scenario in every part: each disease by itself (``nothing``), ``told``, and the finished effects added up with weights
    from all parts (``relatives``) and from this one alone (``relatives_part``). ``further`` gives other arms' weights
    from all parts, and the folders ``known``, ``data_first`` and ``chains`` have the finished scores of other arms."""
    first, others_scores, rows = parts_of(folder, name), [parts_of(folder / way, name) for way in ("known", "data_first", "chains")], []
    if not first:
        return rows
    started, seen = time.time(), pairs_of(list(first.values()))
    weights, chances = combined(seen, len(related))
    print(f"{name}: {len(first)} parts, {len(related)} traits, weights in {time.time() - started:.0f} s; relatives expected {chances.sum():.1f}, true {related.sum()}, found {chances[related].sum():.1f}", flush=True)
    others_weights = further(list(first.values()))
    known = correlations(seen)
    others = ~np.eye(len(related), dtype=bool) & ~related
    print(f"{name}: mean correlation of relatives {known[related].mean() if related.any() else 0.0:.3f}, root mean square of the others {np.sqrt(np.mean(known[others] ** 2)) if others.any() else 0.0:.3f}", flush=True)

    def added(arm: str, seed: int, values: dict[str, np.ndarray], weight: np.ndarray) -> list[dict[str, object]]:
        scores, truth = np.einsum("de,ef,df->d", weight, values["finished_scores"], weight), np.einsum("de,ed->d", weight, values["finished_truth"])
        return rows_of(kinds, name, seed, arm, scores, truth, values["genetic"], commit)

    for seed, values in first.items():
        rows += added("nothing", seed, values, np.eye(len(related)))
        if "told_scores" in values:
            rows += rows_of(kinds, name, seed, "told", np.diag(values["told_scores"]), np.diag(values["told_truth"]), values["genetic"], commit)
        rows += added("relatives", seed, values, weights) + added("relatives_part", seed, values, combined(pairs_of([values]), len(related))[0])
        for arm, weight in others_weights.items():
            rows += added(arm, seed, values, weight)
        for way in others_scores:
            for arm in [key.removesuffix("_scores") for key in way.get(seed, {}) if key.endswith("_scores")]:
                rows += rows_of(kinds, name, seed, arm, np.diag(way[seed][f"{arm}_scores"]), np.diag(way[seed][f"{arm}_truth"]), values["genetic"], commit)
    return rows


def forecast(folder: Path, name: str, related: np.ndarray, kinds: list[tuple[str, np.ndarray]], sizes: Sequence[int], draws: int = 20) -> None:
    """What ``relatives`` would bring in a genome of so many parts as in ``sizes``. The parts at hand say how far the finished effects really go with every disease's true ones, in the held-out
    people; a larger genome only measures that better. For the number of parts at hand this has to give what ``joined`` found."""
    parts = list(parts_of(folder, name).values())
    known = pairs_of(parts)
    truth, scores, genetic = (np.stack([values[key] for values in parts]) for key in ("finished_truth", "finished_scores", "genetic"))
    own = np.diag(known.covariance)
    met = truth.sum(axis=0) * np.trace(known.covariance) / np.trace(scores.sum(axis=0))
    rng = np.random.default_rng(SEED)

    def r2(weight: np.ndarray) -> np.ndarray:
        return np.mean(np.einsum("de,ped->pd", weight, truth) ** 2 / (np.einsum("de,pef,df->pd", weight, scores, weight, optimize=True) * genetic), axis=0)

    def line(values: np.ndarray) -> str:
        return ", ".join(f"{kind} {values[members].mean():.4f}" for kind, members in kinds)

    print(f"{name}: nothing " + line(r2(np.eye(len(related)))), flush=True)
    for size in sizes:
        larger, found, every = size / len(parts), [], []
        for _draw in range(draws):
            noise = rng.standard_normal(met.shape) * np.sqrt(larger * own[:, None] / known.information)
            weights, chances = combined(Pairs(larger * known.covariance, larger * met + noise, known.information), len(related))
            every.append(r2(weights))
            found.append(chances[related].sum())
        print(f"{name}: {size} parts, {np.mean(found):.0f} of {related.sum()} relations found, " + line(np.mean(every, axis=0)), flush=True)


def report(rows: list[dict[str, object]], out: Path) -> None:
    """Writes the rows and prints r2, the slope of the whole score, which is the sum of the parts' scores, the mean of the parts' own slopes, and the change
    of r2 against the first arm with its standard error over the parts."""
    out.write_text(table_text((*FITS, "diseases", "score_size"), rows))
    table = {}
    for row in rows:
        table.setdefault((row["scenario"], row["method"]), {}).setdefault(row["scored"].removesuffix(" cases"), {})[row["seed"]] = (row["r2"], row["slope"], row["score_size"])
    for (name, arm), cells in table.items():
        base = next(own for (scenario, _arm), own in table.items() if scenario == name)
        line = []
        for scored, some in cells.items():
            r2, slope, size = np.array(list(some.values())).T
            gains = r2 - np.array([base[scored][seed][0] for seed in some])
            line.append(f"{scored}: {np.mean(r2):.4f} ({np.average(slope, weights=size):.2f}, parts {np.mean(slope):.2f}; {np.mean(gains):+.4f} +- {np.std(gains, ddof=1) / np.sqrt(len(gains)) if len(gains) > 1 else np.nan:.4f})")
        print(name, arm, ", ".join(line), flush=True)


def cost(records: int = 10_000_000, block: int = 8000) -> None:
    """Seconds for a hundred diseases whose fits have ended: the sums over blocks of LD, the weights, and adding the effects."""
    rng = np.random.default_rng(SEED)
    ld = rng.standard_normal((block, block), dtype=np.float32)
    effects, score = rng.standard_normal((2, block, DISEASES), dtype=np.float32)
    share, blocks = case_counts() / 100_000, records // block
    seconds = {}
    started = time.time()
    for _block in range(blocks):
        product = ld @ effects
        covariance, cross, overlap = effects.T @ product, effects.T @ score, np.sum(product**2, axis=0)
    seconds["sums over blocks of LD"] = time.time() - started
    covariance = np.eye(DISEASES) * 100.0
    curvature, slope = share * (1.0 - share), odds_per_liability(share)
    cross = covariance * curvature + 10.0 * rng.standard_normal(covariance.shape) * np.sqrt(curvature) / slope
    for call in ("weights, with compiling", "weights"):
        started = time.time()
        weights, _chances = combined(pairs(covariance, cross, 0.01 * np.diag(covariance), np.diag(curvature), slope), DISEASES)
        seconds[call] = time.time() - started
    started = time.time()
    for _block in range(blocks):
        effects = effects @ weights.T.astype(np.float32)
    seconds["adding the effects"] = time.time() - started
    print(f"{DISEASES} diseases, {records} records in {blocks} blocks of {block}, {numba.get_num_threads()} threads: "
          + ", ".join(f"{what} {taken:.1f} s" for what, taken in seconds.items())
          + f"; one block of LD {ld.nbytes / 1e6:.0f} MB, all effects {records * DISEASES * 4 / 1e6:.0f} MB, all scores of 100,000 people {100_000 * DISEASES * 4 / 1e6:.0f} MB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("part", "join", "forecast", "cost"))
    parser.add_argument("--parts", type=Path)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[])
    parser.add_argument("--scenarios", nargs="+", choices=tuple(scenarios()), default=tuple(scenarios()))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--commit", default="")
    args = parser.parse_args()
    if args.step == "cost":
        cost()
        return
    if args.step == "part":
        region = Region(args.cohort)
        args.parts.mkdir(parents=True, exist_ok=True)
        for seed in args.seeds:
            for name in args.scenarios:
                started, scenario = time.time(), scenarios()[name]
                np.savez(args.parts / f"{name}_{seed}.npz", **part(region, name, scenario, seed))
                print(f"{name} {seed}: {time.time() - started:.0f} s", flush=True)
        return
    apart = ~np.eye(DISEASES, dtype=bool)
    rows = []
    for name in args.scenarios:
        scenario = scenarios()[name]
        related = apart & np.equal.outer(scenario.related, scenario.related) & (scenario.correlation > 0.0)
        if args.step == "forecast":
            forecast(args.parts, name, related, kinds_of_cases(), (30, 60, 120))
            continue
        rows += joined(args.parts, name, related, kinds_of_cases(), args.commit)
    if rows:
        report(rows, args.out)


if __name__ == "__main__":
    main()
