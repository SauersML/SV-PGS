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

Every arm is the exact posterior (Gibbs sampling) under the law the effects were drawn from, and differs only in what it is told
about the places:

- ``nothing``: every place has the mean popularity.
- ``popularity``: the place's true q for this disease, the most that other diseases could ever tell. The ceiling.
- ``own``: the places where this disease is active. No method can know this.
- ``others``: q as the other diseases' data show it (``popularity``), cleaned of the disease's own chance errors (``evidence``).
- ``others_uncleaned``: the same without the cleaning.
- ``all_diseases``: the disease's own data count among the others', a mistake that is easily made.
- ``records``: in ``same_records``, the true q and which records they are.

    python -m benchmarks.prior_study.shared_places --cohort <cohort/chr22> --seeds 0 --out <fits.tsv>
"""

from __future__ import annotations

import argparse
import platform
import time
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
SWEEPS, BURN = 2000, 300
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


@numba.njit(parallel=True, cache=True, fastmath={"reassoc", "contract"})
def posterior_means(gram, score, curvature, inclusion, variance, scale, sweeps, burn, seeds):
    """E b [fits, records] by Gibbs sampling, each fit with the likelihood exp(s'b - k b'Gb / 2) and the prior b_j = 0 but for
    a share ``inclusion``, which is N(0, scale x variance_j)."""
    fits, records = score.shape
    mean = np.zeros((fits, records))
    for fit in numba.prange(fits):
        np.random.seed(seeds[fit])
        field, effect = score[fit].copy(), np.zeros(records)
        shrunk, odds = np.empty(records), np.empty(records)
        for j in range(records):
            wide = scale[fit] * variance[j]
            shrunk[j] = wide / (1.0 + wide * curvature[fit] * gram[j, j])
            odds[j] = inclusion[fit, j] / (1.0 - inclusion[fit, j]) * np.sqrt(shrunk[j] / wide)
        for sweep in range(burn + sweeps):
            for j in range(records):
                if odds[j] == 0.0:
                    continue
                shift = field[j] + curvature[fit] * gram[j, j] * effect[j]
                ratio = odds[j] * np.exp(min(0.5 * shift * shift * shrunk[j], 600.0))
                share = ratio / (1.0 + ratio)
                if sweep >= burn:
                    mean[fit, j] += share * shift * shrunk[j]
                value = shift * shrunk[j] + np.sqrt(shrunk[j]) * np.random.standard_normal() if np.random.random() < share else 0.0
                if value != effect[j]:
                    step = np.float32(curvature[fit] * (value - effect[j]))
                    row = gram[j]
                    for i in range(records):
                        field[i] -= step * row[i]
                    effect[j] = value
        mean[fit] /= sweeps
    return mean


def evidence(projected: np.ndarray, spectrum: np.ndarray, curvature: np.ndarray, scale: np.ndarray, correlation: np.ndarray, target: int | None) -> np.ndarray:
    """The log evidence of every place and disease that the disease is active there, over that it isn't [places, diseases].

    A place's effects count as Gaussian with their true variance, so the evidence needs only the eigenvalues ``spectrum``
    [places, records] of its LD and the diseases' scores on the eigenvectors, ``projected`` [places, records, diseases].

    With a ``target``, every other disease is first cleaned of it: s_d becomes s_d - g s_t, g the slope of the one on the
    other among the people. Both scores carry the chance errors of the same people, with the correlation r of the two
    diseases, and what is left is independent of the target's: it is the score of disease d beside the target as a covariate,
    with 1 / (1 - r^2) of the information. Without sharing, a place where the target was lucky then looks like any other. The
    target's own column is 0."""
    if target is None:
        gain = np.ones(curvature.size)
        cleaned = projected
    else:
        r = correlation[target].copy()
        r[target] = 0.0
        gain = 1.0 / (1.0 - r**2)
        cleaned = (projected - projected[:, :, target, None] * (r * np.sqrt(curvature / curvature[target]))) * gain
    one_plus = 1.0 + spectrum[:, :, None] * (curvature * gain * scale)
    result = 0.5 * np.sum(scale * cleaned**2 / one_plus - np.log(one_plus), axis=1)
    if target is not None:
        result[:, target] = 0.0
    return result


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
        width = np.sqrt(self.share * self.variance)
        blocks = [slice(first, first + PLACE_RECORDS) for first in range(0, records, PLACE_RECORDS)]
        pairs = [np.linalg.eigh(width[block, None] * self.gram[block, block].astype(np.float64) * width[block]) for block in blocks]
        self.spectrum = np.maximum(np.stack([values for values, _vectors in pairs]), 0.0)
        self.root = np.stack([vectors.T * width[block] for block, (_values, vectors) in zip(blocks, pairs)])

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
    projected = np.concatenate([
        np.einsum("gij,gjd->gid", region.root, copy.reshape(region.places, PLACE_RECORDS, DISEASES).astype(np.float64), optimize=True) for copy in score
    ])
    spectrum = np.tile(region.spectrum, (COPIES, 1))
    uncleaned = evidence(projected, spectrum, curvature, scale, correlation, None)
    everything = popularity(uncleaned)
    told = {
        "nothing": np.full((COPIES * region.places, DISEASES), ACTIVE), "popularity": truth["popularity"].reshape(-1, DISEASES),
        "own": truth["active"].reshape(-1, DISEASES).astype(np.float64),
        "others": np.stack([popularity(np.delete(evidence(projected, spectrum, curvature, scale, correlation, d), d, axis=1)) for d in range(DISEASES)], axis=1),
        "others_uncleaned": np.stack([popularity(np.delete(uncleaned, d, axis=1)) for d in range(DISEASES)], axis=1),
        "all_diseases": np.repeat(everything[:, None], DISEASES, axis=1),
    }
    if scenario == "same_records":
        told["records"] = told["popularity"]
    genetic = region.within_groups(truth["genetic"][test], test)
    tested = region.genotypes[test]
    rows = []
    for arm, q in told.items():
        inclusion = q.reshape(COPIES, region.places, DISEASES)[:, region.place] * region.share[None, :, None]
        if arm == "records":
            inclusion = np.minimum(q.reshape(COPIES, region.places, DISEASES)[:, region.place] * truth["chosen"], 1.0 - 1e-9)
        fits = COPIES * DISEASES
        means = posterior_means(
            region.gram, score.transpose(0, 2, 1).reshape(fits, -1).copy(), np.tile(curvature, COPIES), inclusion.transpose(0, 2, 1).reshape(fits, -1).copy(),
            region.variance, np.tile(scale, COPIES), SWEEPS, BURN, np.arange(fits) + 1_000_000 * seed,
        ).reshape(COPIES, DISEASES, -1)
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
        print(f"{scenario} {strength} seed {seed} {arm}: r2 (slope) by cases {line}; {time.time() - started:.0f} s", flush=True)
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
