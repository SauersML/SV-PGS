"""How much does a disease with few cases gain when the other diseases of the same people say where in the genome effects lie?

100 made-up diseases on the people and records of a cohort (``cohort.py``). The records are cut into places of PLACE_RECORDS
neighbours. A disease is active in a place with probability q, the place's popularity, and an active place holds
CAUSAL_PER_PLACE records with an effect on average. The effects themselves are independent between diseases, signs included: only
the places are shared. The scenarios differ in how the popularity is spread, its mean is ACTIVE in all of them:

- ``none``: q is the same everywhere, nothing is shared. ``none_together``: the same, and related diseases occur together far
  more often (a correlation of 0.8 instead of 0.3 between what isn't genetic in their liabilities).
- ``some``: a tenth of the places is active in every second disease and holds half of all effects.
- ``strong``: a tenth of the places is active in nine of ten diseases and holds nine tenths of the effects.
- ``groups``: ten groups of ten related diseases; each group has its own tenth of the places.
- ``same_records``: ``some``, and all diseases active in a place have their effects at the same records.

One region is far too small for this, so a genome is COPIES of it: in each copy the people are shuffled within their ancestry
group, which leaves the LD as it is and makes the copies independent. Effects are drawn on the liability scale, and cases are
the people above a threshold.

Every arm is the exact posterior (Gibbs sampling, ``posterior``) under the law the effects were drawn from, and differs only
in what it is told or learns about the places:

- ``nothing``: every place has the mean popularity.
- ``popularity``: the place's true q for this disease, the most that other diseases could ever tell. The ceiling.
- ``own``: the places where this disease is active. No method can know this.
- ``records``: in ``same_records``, the true q and which records they are.
- ``together``: ``nothing``, but all diseases in one likelihood, with the correlation of their chance errors.
- ``joint``: ``together``, and the popularity of every place is learned with the effects. Nothing can learn it better.
- ``others``: in two steps, as a package could do it. ``nothing`` says for every disease how likely it is active in a place;
  the other diseases' answers give the place's q (``popularity``), and the disease is fitted again with it.
- ``others_10``, ``others_30``: the same with so many other diseases only.
- ``others_shifted``: the same with places that begin half a place later than the true ones, whose borders nobody knows.
- ``others_cleaned``: ``others`` with the answers of ``together``, which are clean of the chance errors that diseases share.
- ``others_by_type``: the same, but places come in types, and each type is active for its own diseases (``typed_popularity``).

    python -m benchmarks.prior_study.shared_places --cohort <cohort> --seeds 0 --out <fits.tsv>
"""

from __future__ import annotations

import argparse
import platform
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numba
import numpy as np
from scipy.stats import norm

from benchmarks.prior_study.traits import ALPHA
from benchmarks.summarize import FITS, table_text
from sv_pgs.dosage_store import CODES_PER_DOSAGE

SEED = 20261216
SCENARIOS = ("none", "none_together", "some", "strong", "groups", "same_records")
STRENGTHS = (0.0008, 0.004)
"""The heritability of one copy of the region. 5 Mb carry 0.0008 of a genome's 0.5; the second is five times as strong."""
COPIES = 10
PLACE_RECORDS = 100
ACTIVE, CAUSAL_PER_PLACE = 0.1, 2.0
HUBS, HUB_POPULARITY = 0.1, {"some": 0.5, "same_records": 0.5, "strong": 0.9, "groups": 0.8}
SV_OFTEN, SV_LARGE = 3.0, 2.0
"""An SV is causal so many times as often as another record of its place, with so many times the variance."""
GROUPS = 10
TOGETHER = {"none_together": 0.8}
TOGETHER_OTHERWISE = 0.3
CASES = (50, 200, 500, 2000)
PER_CASES = 10
OTHERS = (0.01, 0.3)
"""The remaining diseases' shares of cases, evenly spread on the log scale."""
DISEASES = 100
SWEEPS, BURN, ROUND = 2000, 300, 20
"""Of the sampler; after every ROUND sweeps the law of the places is drawn anew."""
GRID = 1.0 / (1.0 + np.exp(-np.linspace(-6.0, 4.0, 41)))
"""The popularities a place can have where they are learned."""


def popularities(scenario: str, places: int, rng: np.random.Generator) -> np.ndarray:
    """The true q of every place for every disease [places, DISEASES]. Disease d belongs to group d mod GROUPS."""
    if scenario in ("none", "none_together"):
        return np.full((places, DISEASES), ACTIVE)
    high = HUB_POPULARITY[scenario]
    low = (ACTIVE - HUBS * high) / (1.0 - HUBS)
    if scenario == "groups":
        return np.where(rng.random((places, GROUPS)) < HUBS, high, low)[:, np.arange(DISEASES) % GROUPS]
    return np.repeat(np.where(rng.random(places) < HUBS, high, low)[:, None], DISEASES, axis=1)


@numba.njit(cache=True, fastmath={"reassoc", "contract"})
def _move(left, row, step):
    for i in range(left.size):
        left[i] -= step * row[i]


@numba.njit(parallel=True, cache=True, fastmath={"reassoc", "contract"})
def _sweeps(gram, left, effect, holding, kind, mean, activity, found, beside, pull, curvature, scale, share, variance, starts, empty, active, weights, learn, count, keep, seed):
    """``count`` sweeps over every copy, in place. ``left`` [copies, diseases, records] is the score that the effects leave,
    ``holding`` [copies, places, diseases] the number of effects of a disease in a place, whose records begin at ``starts``, ``kind`` [copies, places] a place's row
    of ``active`` [kinds, diseases], the probabilities of being active. Adds to ``mean`` the effects' conditional means and to
    ``activity`` the probability that a disease is active in a place; ``found`` counts the places of each kind."""
    copies, diseases, records = left.shape
    kinds, places = active.shape[0], holding.shape[1]
    log_active, log_not = np.log(np.maximum(active, 1e-300)), np.log(np.maximum(1.0 - active, 1e-300))
    for copy in numba.prange(copies):
        np.random.seed(seed + copy)
        shrunk, root, precision = np.empty((diseases, records)), np.empty((diseases, records)), np.empty((diseases, records))
        for d in range(diseases):
            for j in range(records):
                wide = scale[d] * variance[j]
                precision[d, j] = curvature[d] ** 2 * pull[d, 0] * gram[j, j]
                shrunk[d, j] = wide / (1.0 + wide * precision[d, j])
                root[d, j] = np.sqrt(shrunk[d, j] / wide)
        belongs, field, chances, shifted = np.empty(kinds), np.empty(records), np.empty(records), np.empty(records)
        for _sweep in range(count):
            for g in range(places):
                belongs[:] = np.log(weights)
                for d in range(diseases):
                    q = active[kind[copy, g], d]
                    chance = 1.0 if holding[copy, g, d] > 0 else q * empty[g] / (q * empty[g] + 1.0 - q)
                    if keep:
                        activity[copy, g, d] += chance
                    if learn:
                        belongs += log_active[:, d] if np.random.random() < chance else log_not[:, d]
                if learn:
                    belongs = np.exp(belongs - belongs.max())
                    target, chosen = np.random.random() * belongs.sum(), 0
                    while chosen < kinds - 1 and target > belongs[chosen]:
                        target -= belongs[chosen]
                        chosen += 1
                    kind[copy, g] = chosen
                    found[copy, chosen] += 1.0
            for d in range(diseases):
                for g in range(places):
                    q = active[kind[copy, g], d]
                    if q == 0.0:
                        continue
                    first, last = starts[g], starts[g + 1]
                    if holding[copy, g, d] == 0:
                        # Nearly always no effect enters an empty place. One number says whether and where one does, and all its
                        # records are looked at together, with e^x as (1 + y + y^2 / 2)^256, y = x / 256: right to 3e-4 up to 5.
                        size, often, small, relative = last - first, share[first:last], shrunk[d, first:last], root[d, first:last]
                        for i in range(size):
                            field[i] = 0.0
                        for other in range(beside.shape[1]):
                            weight = pull[d, other]
                            if weight != 0.0:
                                beside_left = left[copy, beside[d, other], first:last]
                                for i in range(size):
                                    field[i] += weight * beside_left[i]
                        far, total = 0, 0.0
                        for i in range(size):
                            shift = curvature[d] * field[i]
                            half = 0.5 * shift * shift * small[i]
                            far += half > 5.0
                            y = half / 256.0
                            y = 1.0 + y + 0.5 * y * y
                            y = y * y
                            y = y * y
                            y = y * y
                            y = y * y
                            y = y * y
                            y = y * y
                            y = y * y
                            y = y * y
                            none = q * empty[g] / (1.0 - often[i])
                            ratio = none * often[i] / (none * (1.0 - often[i]) + 1.0 - q) * relative[i] * y
                            chances[i] = ratio / (1.0 + ratio)
                            total += chances[i]
                            shifted[i] = shift * small[i]
                        if far == 0:
                            target, enters = np.random.random(), size
                            if target >= 1.0 - total:
                                stay = 1.0
                                for i in range(size):
                                    stay *= 1.0 - chances[i]
                                    if stay < target:
                                        enters = i
                                        break
                            if keep:
                                for i in range(min(enters + 1, size)):
                                    mean[copy, d, first + i] += chances[i] * shifted[i]
                            if enters == size:
                                continue
                            j = first + enters
                            value = shifted[enters] + np.sqrt(shrunk[d, j]) * np.random.standard_normal()
                            _move(left[copy, d], gram[j], np.float32(curvature[d] * value))
                            effect[copy, d, j], holding[copy, g, d], first = value, 1, j + 1
                    for j in range(first, last):
                        now = effect[copy, d, j]
                        if holding[copy, g, d] - (now != 0.0) > 0:
                            odds = share[j] / (1.0 - share[j])
                        else:
                            none = q * empty[g] / (1.0 - share[j])
                            odds = none * share[j] / (none * (1.0 - share[j]) + 1.0 - q)
                        here = 0.0
                        for other in range(beside.shape[1]):
                            if pull[d, other] != 0.0:
                                here += pull[d, other] * left[copy, beside[d, other], j]
                        shift = curvature[d] * here + precision[d, j] * now
                        ratio = odds * root[d, j] * np.exp(min(0.5 * shift * shift * shrunk[d, j], 600.0))
                        chance = ratio / (1.0 + ratio)
                        if keep:
                            mean[copy, d, j] += chance * shift * shrunk[d, j]
                        value = shift * shrunk[d, j] + np.sqrt(shrunk[d, j]) * np.random.standard_normal() if np.random.random() < chance else 0.0
                        if value != now:
                            _move(left[copy, d], gram[j], np.float32(curvature[d] * (value - now)))
                            effect[copy, d, j] = value
                            holding[copy, g, d] += (value != 0.0) - (now != 0.0)


@dataclass(frozen=True)
class Law:
    """The law of the effects and of the data. An active place's record j has an effect with probability ``share`` [records]; its
    variance for disease d is ``scale`` [diseases] x ``variance`` [records]. A person's yes or no has the variance
    ``curvature`` [diseases], and an effect moves it by curvature x effect."""

    gram: np.ndarray
    place: np.ndarray
    share: np.ndarray
    variance: np.ndarray
    curvature: np.ndarray
    scale: np.ndarray


def posterior(law: Law, score: np.ndarray, active: np.ndarray, kind: np.ndarray | None, correlation: np.ndarray | None, seed: int, sweeps: int = SWEEPS, burn: int = BURN) -> tuple[np.ndarray, np.ndarray]:
    """E b [copies, diseases, records] and P(active) [copies x places, diseases], from ``score`` [copies, records, diseases].

    ``active`` [kinds, diseases] holds the probability of being active for each kind of place, and ``kind`` which kind every
    place is. Without it the kinds are learned with the effects, and so is how often each occurs.

    With the diseases' ``correlation`` among the people their chance errors have the covariance Sigma = correlation x
    sqrt(k_d k_e), and the likelihood is exp(tr(W (B'S - B'G B / 2))), W = Sigma^-1, B the effects x curvature. What chance did to one disease
    then no longer counts as evidence for another that the same people have. Without it every disease stands alone."""
    copies, records, diseases = score.shape
    places = int(law.place[-1]) + 1
    size = np.sqrt(law.curvature)
    inverse = np.diag(1.0 / law.curvature) if correlation is None else np.linalg.inv(correlation * np.outer(size, size))
    # An entry that moves another disease's score by less than a hundredth of its own chance error is left out.
    matters = np.abs(inverse) * np.outer(size, size) > 0.01
    width = int(matters.sum(axis=1).max())
    beside, pull = np.zeros((diseases, width), dtype=np.int64), np.zeros((diseases, width))
    for d in range(diseases):
        others = [d, *(e for e in np.flatnonzero(matters[d]) if e != d)]
        beside[d, : len(others)], pull[d, : len(others)] = others, inverse[d, others]
    left, effect = np.ascontiguousarray(score.transpose(0, 2, 1), dtype=np.float32).copy(), np.zeros((copies, diseases, records), dtype=np.float32)
    holding, mean, activity = np.zeros((copies, places, diseases), dtype=np.int64), np.zeros((copies, diseases, records)), np.zeros((copies, places, diseases))
    empty, starts = np.exp(np.bincount(law.place, np.log1p(-law.share))), np.searchsorted(law.place, np.arange(places + 1))
    learn = kind is None
    kinds = np.full((copies, places), np.argmin(np.abs(active.mean(axis=1) - ACTIVE))) if learn else np.asarray(kind, dtype=np.int64).reshape(copies, places).copy()
    weights, rng = np.full(len(active), 1.0 / len(active)), np.random.default_rng(seed)
    for first in range(0, burn + sweeps, ROUND):
        found = np.zeros((copies, len(active)))
        _sweeps(law.gram, left, effect, holding, kinds, mean, activity, found, beside, pull, law.curvature, law.scale, law.share, law.variance, starts, empty,
                np.ascontiguousarray(active), weights, learn, ROUND, first >= burn, int(rng.integers(2**31)))
        if learn:
            weights = np.maximum(rng.dirichlet(found.sum(axis=0) / ROUND + 1.0 / len(active)), 1e-300)
    kept = len(range(0, burn + sweeps, ROUND)) - len(range(0, burn, ROUND))
    return mean / (kept * ROUND), activity.reshape(-1, diseases) / (kept * ROUND)


def popularity(log_evidence: np.ndarray, rounds: int = 200) -> np.ndarray:
    """What to expect of a place's q [places] from the diseases' evidence [places, diseases] there. A disease is active with
    probability q, and the law of q over the places is learned from all of them (its weights on GRID, by EM)."""
    likelihood = np.zeros((len(log_evidence), GRID.size))
    for column, q in enumerate(GRID):
        likelihood[:, column] = np.logaddexp(np.log1p(-q), np.log(q) + log_evidence).sum(axis=1)
    likelihood = np.exp(likelihood - likelihood.max(axis=1, keepdims=True))
    weights = np.full(GRID.size, 1.0 / GRID.size)
    for _round in range(rounds):
        share = likelihood * weights
        share /= share.sum(axis=1, keepdims=True)
        weights = share.mean(axis=0)
    share = likelihood * weights
    return share @ GRID / share.sum(axis=1)


def _typed_likelihood(evidence: np.ndarray, active: np.ndarray) -> np.ndarray:
    """log P(evidence of a place | its type) [places, types], up to a constant; ``evidence`` is e^(log evidence)."""
    return np.stack([np.log1p(row * (evidence - 1.0)).sum(axis=1) for row in active], axis=1)


def _learn_types(evidence: np.ndarray, count: int, pull: float, rounds: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """The types' weights and P(active | type, disease) [types, diseases] by EM. A type's diseases lie around its mean, which
    counts as much as ``pull`` places. The first type is the average place; each further one starts at the place that the
    types so far explain worst, compared with what that place says by itself."""

    def activity(active: np.ndarray) -> np.ndarray:
        return active * evidence / (1.0 + active * (evidence - 1.0))

    active, weights = np.full((1, evidence.shape[1]), activity(np.full(evidence.shape[1], ACTIVE)).mean()), np.ones(1)
    alone = np.full(evidence.shape, active[0, 0])
    for _round in range(20):
        found = activity(alone)
        alone = (found + pull * found.mean(axis=1, keepdims=True)) / (1.0 + pull)
    best = np.log1p(alone * (evidence - 1.0)).sum(axis=1)
    while True:
        for _round in range(rounds):
            joint = _typed_likelihood(evidence, active) + np.log(weights)
            share = np.exp(joint - joint.max(axis=1, keepdims=True))
            share /= share.sum(axis=1, keepdims=True)
            counts = np.stack([share[:, kind] @ activity(active[kind]) for kind in range(len(active))])
            total = share.sum(axis=0)[:, None]
            mean = (counts.mean(axis=1, keepdims=True) + ACTIVE) / (total + 1.0)
            active = np.clip((counts + pull * mean) / (total + pull), 1e-4, 1.0 - 1e-4)
            weights = np.maximum(total[:, 0] / total.sum(), 1e-12)
        if len(active) == count:
            return weights, active
        worst = int(np.argmax(best - _typed_likelihood(evidence, active).max(axis=1)))
        active, weights = np.vstack([active, np.clip(alone[worst], 1e-4, 1.0 - 1e-4)]), np.append(weights * (1.0 - 1.0 / (len(active) + 1)), 1.0 / (len(active) + 1))


def typed_popularity(log_evidence: np.ndarray) -> tuple[np.ndarray, str]:
    """What to expect of every place's q for every disease [places, diseases] when places come in types, each with its own
    probability of being active for each disease, and what was learned. The number of types and how close the diseases of a
    type lie are the best ones on places held out. A disease's place gets its type from the other diseases alone, and what that
    type means for the disease from its other places: its own data at the place never count twice."""
    evidence = np.exp(np.minimum(log_evidence, 300.0))
    diseases = np.arange(evidence.shape[1])
    fold = np.random.default_rng(SEED).permutation(len(evidence)) % 4

    def learned_without(side: int, count: int, pull: float) -> tuple[np.ndarray, np.ndarray]:
        return _learn_types(evidence[fold != side], count, pull)

    def held_out(count: int, pull: float) -> float:
        models = [learned_without(side, count, pull) for side in range(4)]
        return sum(np.logaddexp.reduce(_typed_likelihood(evidence[fold == side], active) + np.log(weights), axis=1).sum() for side, (weights, active) in enumerate(models))

    value = {(count, pull): held_out(count, pull) for count in (1, 2, 4, 8, 16) for pull in (3.0, 30.0, 300.0)}
    count, pull = max(value, key=value.get)
    result = np.empty(evidence.shape)
    for side in range(4):
        weights, active = learned_without(side, count, pull)
        there = evidence[fold == side]
        for disease in diseases:
            others = diseases != disease
            joint = _typed_likelihood(there[:, others], active[:, others]) + np.log(weights)
            share = np.exp(joint - joint.max(axis=1, keepdims=True))
            result[fold == side, disease] = share @ active[:, disease] / share.sum(axis=1)
    return result, f"{count} types, pull {pull:.0f}, {value[count, pull] - value[1, 300.0]:.0f} nats above one type on places held out"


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


def case_counts() -> np.ndarray:
    """The number of cases of each disease in 100,000 people. Neighbours differ in it, so every group of diseases has all kinds."""
    others = np.exp(np.linspace(*np.log(OTHERS), DISEASES - PER_CASES * len(CASES)))
    counts = np.concatenate([np.repeat(CASES, PER_CASES), np.rint(100_000 * others).astype(np.int64)])
    return counts[np.random.default_rng(SEED).permutation(DISEASES)]


def diseases(region: Region, scenario: str, strength: float, seed: int) -> dict[str, np.ndarray]:
    """One genome's truth and the diseases of all people."""
    rng = np.random.default_rng([SEED, SCENARIOS.index(scenario), STRENGTHS.index(strength), seed])
    records, people, heritability = region.place.size, region.group.size, strength * COPIES
    q = popularities(scenario, COPIES * region.places, rng).reshape(COPIES, region.places, DISEASES)
    active = rng.random(q.shape) < q
    shape = (COPIES, records, 1 if scenario == "same_records" else DISEASES)
    chosen = rng.random(shape) < region.share[None, :, None]
    causal = chosen & active[:, region.place]
    effects = np.where(causal, rng.standard_normal(causal.shape), 0.0) * np.sqrt(heritability * region.variance)[None, :, None]
    genetic = np.zeros((people, DISEASES), dtype=np.float32)
    orders = [region.shuffled(rng) for _copy in range(COPIES)]
    for order, copy in zip(orders, effects):
        genetic[order] += region.genotypes @ copy.astype(np.float32)
    together = TOGETHER.get(scenario, TOGETHER_OTHERWISE)
    common = rng.standard_normal((people, GROUPS))[:, np.arange(DISEASES) % GROUPS]
    liability = genetic + np.sqrt(1.0 - heritability) * (np.sqrt(together) * common + np.sqrt(1.0 - together) * rng.standard_normal((people, DISEASES)))
    share = case_counts() / 100_000
    ill = liability > np.array([np.quantile(column, 1.0 - cases) for column, cases in zip(liability.T, share)])
    return {"popularity": q, "active": active, "chosen": chosen, "genetic": genetic, "orders": np.array(orders), "ill": ill, "share": share}


def records_known(law: Law, score: np.ndarray, q: np.ndarray, chosen: np.ndarray, seed: int) -> np.ndarray:
    """E b when the records with an effect in active places are known, ``chosen`` [copies, records], beside every place's q."""
    parts = []
    for copy, values in enumerate(score):
        # Truly every one of them has an effect in an active place. With 1 in place of 0.9 the sampler could never leave an
        # empty place, where all would have to enter at once.
        only = replace(law, share=np.where(chosen[copy], 0.9, 1e-9))
        places = int(law.place[-1]) + 1
        parts.append(posterior(only, values[None], q[copy * places : (copy + 1) * places], np.arange(places), None, seed + copy)[0])
    return np.concatenate(parts)


def study(region: Region, scenario: str, strength: float, seed: int) -> list[dict[str, object]]:
    started = time.time()
    truth = diseases(region, scenario, strength, seed)
    share, test, training = truth["share"], np.flatnonzero(region.test), np.flatnonzero(~region.test)
    curvature = share * (1.0 - share)
    # An effect on the liability becomes one on the log odds, to first order.
    slope_of_odds = norm.pdf(norm.ppf(share)) / curvature
    scale = strength * COPIES * slope_of_odds**2
    ill = np.zeros((region.group.size, DISEASES), dtype=np.float32)
    ill[training] = region.within_groups(truth["ill"][training], training)
    score = np.stack([region.training.T @ ill[order[training]] for order in truth["orders"]])  # copies, records, diseases
    correlation = np.corrcoef(ill[training].T)
    off = np.abs(correlation[~np.eye(DISEASES, dtype=bool)])
    print(f"{scenario} {strength} seed {seed}: correlation of two diseases among the people, median {np.median(off):.3f}, largest {off.max():.3f}", flush=True)
    law = Law(region.gram, region.place, region.share, region.variance, curvature, scale)
    every = np.arange(COPIES * region.places)
    average, popular = np.full((1, DISEASES), ACTIVE), truth["popularity"].reshape(-1, DISEASES)
    first = {
        "nothing": posterior(law, score, average, 0 * every, None, seed),
        "together": posterior(law, score, average, 0 * every, correlation, seed),
        "popularity": posterior(law, score, popular, every, None, seed),
        "own": posterior(law, score, truth["active"].reshape(-1, DISEASES).astype(np.float64), every, None, seed),
        "joint": posterior(law, score, np.repeat(GRID[:, None], DISEASES, axis=1), None, correlation, seed),
    }
    fitted = {arm: means for arm, (means, _activity) in first.items()}
    print(f"{scenario} {strength} seed {seed}: {len(first)} posteriors; {time.time() - started:.0f} s", flush=True)

    def evidence(chance: np.ndarray) -> np.ndarray:
        """How much more likely the data are if a disease is active in a place, as a fit without places saw it."""
        chance = np.clip(chance, 1e-12, 1.0 - 1e-12)
        return np.log(chance / (1.0 - chance)) - np.log(ACTIVE / (1.0 - ACTIVE))

    def from_others(values: np.ndarray, count: int = DISEASES - 1) -> np.ndarray:
        """Every disease's q from ``count`` other diseases."""
        draws = np.random.default_rng(seed)
        chosen = [draws.permutation(np.delete(np.arange(DISEASES), d))[:count] for d in range(DISEASES)]
        return np.stack([popularity(values[:, others]) for others in chosen], axis=1)

    alone, clean = evidence(first["nothing"][1]), evidence(first["together"][1])
    later = np.minimum((np.arange(region.place.size) + PLACE_RECORDS // 2) // PLACE_RECORDS, region.places - 1)
    shifted = replace(law, place=later)
    typed, learned = typed_popularity(clean)
    told = {
        "others": (law, from_others(alone)), "others_10": (law, from_others(alone, 10)), "others_30": (law, from_others(alone, 30)),
        "others_shifted": (shifted, from_others(evidence(posterior(shifted, score, average, 0 * every, None, seed)[1]))),
        "others_cleaned": (law, from_others(clean)), "others_by_type": (law, typed),
    }
    for arm, (places, q) in told.items():
        fitted[arm] = posterior(places, score, q, every, None, seed)[0]
        near = np.corrcoef(np.log(q).ravel(), np.log(popular).ravel())[0, 1] if np.ptp(popular) else np.nan
        print(f"{scenario} {strength} seed {seed} {arm}: learned q from {q.min():.3f} to {q.max():.3f}, mean {q.mean():.3f}, correlation of its log with the truth's {near:.2f}", flush=True)
    print(f"{scenario} {strength} seed {seed}: {learned}; {time.time() - started:.0f} s", flush=True)
    if scenario == "same_records":
        fitted["records"] = records_known(law, score, popular, truth["chosen"][:, :, 0], seed)
    genetic = region.within_groups(truth["genetic"][test], test)
    tested = region.genotypes[test]
    rows = []
    for arm, means in fitted.items():
        scores = np.zeros((region.group.size, DISEASES), dtype=np.float32)
        for order, copy in zip(truth["orders"], means):
            scores[order[test]] += tested @ copy.T.astype(np.float32)
        scored = region.within_groups(scores[test], test) / slope_of_odds
        across, own, true = (np.sum(first * second, axis=0) for first, second in ((genetic, scored), (scored, scored), (genetic, genetic)))
        counts = np.rint(100_000 * share).astype(np.int64)
        kinds = [(str(cases), counts == cases) for cases in CASES]
        rest = ~np.isin(counts, CASES)
        kinds += [("1000 to 5000", rest & (counts < 5000)), ("5000 to 30000", rest & (counts >= 5000))]
        for cases, members in kinds:
            rows.append({
                "scenario": scenario, "heritability": strength * COPIES, "seed": seed, "trained": "all", "people": training.size, "records": COPIES * region.place.size,
                "variants": "all", "method": arm, "scored": f"{cases} cases", "r2": float(np.mean((across**2 / (own * true))[members])),
                "slope": float(across[members].sum() / own[members].sum()), "diseases": int(members.sum()), "python": platform.python_version(),
            })
        line = ", ".join(f"{row['scored'].removesuffix(' cases')}: {row['r2']:.4f} ({row['slope']:.2f})" for row in rows[-len(kinds) :])
        print(f"{scenario} {strength} seed {seed} {arm}: r2 (slope) by cases {line}", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=SCENARIOS)
    parser.add_argument("--strengths", type=float, nargs="+", choices=STRENGTHS, default=STRENGTHS)
    parser.add_argument("--commit", default="")
    args = parser.parse_args()
    region = Region(args.cohort)
    effective = region.gram.shape[0] ** 2 / float(np.sum(np.square(region.gram / np.sqrt(np.outer(np.diag(region.gram), np.diag(region.gram))), dtype=np.float64)))
    print(f"{region.gram.shape[0]} records, {region.places} places, {len(region.training)} people train; independent records by the sum of r^2: {effective:.0f}", flush=True)
    rows = []
    for seed in args.seeds:
        for scenario in args.scenarios:
            for strength in args.strengths:
                rows += [row | {"commit": args.commit} for row in study(region, scenario, strength, seed)]
                args.out.write_text(table_text((*FITS, "diseases"), rows))


if __name__ == "__main__":
    main()
