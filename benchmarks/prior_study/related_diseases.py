"""What does a rare disease gain from a common relative? The page is benchmarks/results/related_diseases.

A hundred made-up diseases on the same real mosaics. Relatives have effects at the same records, with a correlation; who is
related, and what else makes diseases occur together, is the scenario's. Three steps:

    python -m benchmarks.prior_study.related_diseases part --cohort COHORT --parts OUT --seeds 0
    python -m benchmarks.prior_study.related_diseases join --parts OUT --out fits.tsv
    python -m benchmarks.prior_study.related_diseases cost

``part`` simulates and fits one sixtieth of a genome. ``join`` learns from all parts who is related and adds up the finished
effects of the relatives (``combined``). It needs a few matrices of diseases x diseases from every part and no genotypes. ``cost``
times what that adds to separate fits, on random numbers of a real study's size.
"""

from __future__ import annotations

import argparse
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import numba
import numpy as np
from scipy.stats import norm

from benchmarks.prior_study.shared_places import ACTIVE, CASES, COPIES, DISEASES, GROUPS, OTHERS, PER_CASES, SEED, Region, _move
from benchmarks.summarize import FITS, table_text

HERITABILITY = 0.008
SWEEPS, BURN = 2000, 300
RARE = PER_CASES * len(CASES)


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


@numba.njit(parallel=True, cache=True, fastmath={"reassoc", "contract"})
def _sample(gram, score, first, curvature, share, variance, sweeps, burn, seed):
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
                prior[j] += 0.5 * np.log(shrunk[i, j] / variance[j])
        for sweep in range(sweeps + burn):
            for j in range(records):
                if prior[j] == -np.inf:
                    continue
                odds = prior[j]
                for i in range(width):
                    moved[i] = left[i, j] + curvature[begin + i] * gram[j, j] * effect[i, j]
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
    means = _sample(gram, turned, first, precision, np.repeat(share[None], len(labels), axis=0), variance, sweeps, burn, seed)[0]
    result = np.empty(means.shape)
    for own, begin, turn in zip(members, first, turns):
        result[:, own] = np.einsum("de,cej->cdj", turn, means[:, begin : begin + len(own)])
    return result


def odds_per_liability(share: np.ndarray) -> np.ndarray:
    """An effect on the liability becomes one on the log odds, to first order."""
    return norm.pdf(norm.ppf(share)) / (share * (1.0 - share))


def part(region: Region, name: str, scenario: Scenario, seed: int) -> dict[str, np.ndarray]:
    """One part of the genome, simulated and fitted, as matrices of diseases x diseases. Effects and genetic values are on the
    liability scale. ``covariance`` is that of the finished scores in training, b_d'G b_e; ``cross`` [e, d] is b_e'(score of d);
    ``overlap`` [e] is the variance of b_e'G b for the effects b of an unrelated disease."""
    rng = np.random.default_rng([SEED, list(scenarios()).index(name), seed])
    records, people = region.place.size, region.group.size
    test, training = np.flatnonzero(region.test), np.flatnonzero(~region.test)
    share = case_counts() / 100_000
    curvature, slope = share * (1.0 - share), odds_per_liability(share)
    often = ACTIVE * region.share
    causal = rng.random((COPIES, records, DISEASES)) < often[None, :, None]
    common, own = rng.standard_normal((2, COPIES, records, DISEASES))
    rho = scenario.correlation
    effects = np.where(causal[:, :, scenario.related], np.sqrt(rho) * common[:, :, scenario.related] + np.sqrt(1.0 - rho) * own, 0.0)
    effects *= np.sqrt(HERITABILITY * region.variance)[None, :, None]
    genetic, orders = np.zeros((people, DISEASES), dtype=np.float32), [region.shuffled(rng) for _copy in range(COPIES)]
    for order, copy in zip(orders, effects):
        genetic[order] += region.genotypes @ copy.astype(np.float32)
    rest = np.sqrt(scenario.common) * rng.standard_normal((people, DISEASES))[:, scenario.together] + np.sqrt(1.0 - scenario.common) * rng.standard_normal((people, DISEASES))
    liability = genetic + np.sqrt(1.0 - HERITABILITY) * rest
    ill = np.zeros((people, DISEASES), dtype=np.float32)
    diagnosed = liability > np.array([np.quantile(column, 1.0 - cases) for column, cases in zip(liability.T, share)])
    ill[training] = region.within_groups(diagnosed[training], training)
    score = np.stack([region.training.T @ ill[order[training]] for order in orders])
    correlation = np.corrcoef(ill[training].T)
    errors = correlation * np.sqrt(np.outer(curvature, curvature))
    kin = np.where(np.equal.outer(scenario.related, scenario.related), rho, 0.0) + (1.0 - rho) * np.eye(DISEASES)
    prior = HERITABILITY * kin * np.outer(slope, slope)
    alone = posterior(region.gram, score, np.arange(DISEASES), errors, prior, curvature, often, region.variance, seed)
    fitted = {"nothing": alone}
    if rho > 0.0:
        fitted["told"] = posterior(region.gram, score, scenario.related, errors, prior, curvature, often, region.variance, seed)
    truth = region.within_groups(genetic[test], test)
    result = {"correlation": correlation, "genetic": np.sum(truth**2, axis=0)}
    result["covariance"] = sum(copy @ region.gram.astype(np.float64) @ copy.T for copy in alone) / np.outer(slope, slope)
    result["overlap"] = HERITABILITY * sum((copy @ region.gram.astype(np.float64)) ** 2 @ (often * region.variance) for copy in alone) / slope**2
    result["cross"] = sum(copy @ values for copy, values in zip(alone, score.astype(np.float64))) / np.outer(slope, slope)
    for arm, means in fitted.items():
        scores = np.zeros((people, DISEASES), dtype=np.float32)
        for order, copy in zip(orders, means):
            scores[order[test]] += region.genotypes[test] @ (copy / slope[:, None]).T.astype(np.float32)
        scores = region.within_groups(scores[test], test)
        result[f"{arm}_scores"], result[f"{arm}_truth"] = scores.T @ scores, scores.T @ truth
    return result


def combined(covariance: np.ndarray, cross: np.ndarray, overlap: np.ndarray, correlation: np.ndarray, share: np.ndarray,
             sweeps: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """The weights [targets, diseases] that turn finished effects into better ones, and how likely each disease is a relative.

    ``covariance``, ``cross`` and ``overlap`` are those of ``part``, summed over the genome. The finished effects are posterior means, so that b_e'G(true effects of e) is b_e'G b_e on average.
    Then b_e's_e says how much chance error of e went into b_e, and the correlation of the diseases how much of that is in the score of d.
    Without it, b_e's_d is k_d b_e'G(true effects of d) plus noise. Its regression on all b_e gives m, what the others say about d.

    b_d and m overlap, because the relatives' effects lie where d's own do and because of shared chance errors. The two are added with
    the weights that solve their normal equations; both are posterior means, so the right side is b_d'G b_d and m'G m."""
    curvature, slope = share * (1.0 - share), odds_per_liability(share)
    own = np.diag(covariance)
    errors = correlation * np.sqrt(np.outer(curvature, curvature))
    # A score on the liability scale is k_d G(effects of d) + its error, the error over the slope of d.
    chance = np.diag(cross) - curvature * own
    shared = errors / np.diag(errors)[:, None] * slope[:, None] / slope[None, :]
    met = (cross - shared * chance[:, None]) / curvature[None, :]
    # The noise of b_e'G(effects of d): chance errors, and what the effects of an unrelated disease would give.
    size = np.sqrt(own)
    information = 1.0 / (1.0 / (curvature * slope**2) + np.mean(overlap / own))
    unit = covariance / np.outer(size, size)
    field = ((met / size[:, None]) * information).T[None]
    # The other diseases stand for the variants: a few of them are relatives. How many, and how close, is learned from all targets;
    # the start counts as one relative with a weight of .5 for every target's hundred.
    often, square = 1.0 / DISEASES, 0.25
    others = 1.0 - np.eye(len(share))
    for step in range(30):
        last = step == 29
        mean, squares, chances = _sample(unit.astype(np.float32), field.astype(np.float32), np.arange(len(share) + 1), information,
                                         often * others, square * own, sweeps if last else 200, 100, SEED + step)
        found = chances[0].sum()
        often = (found + 1.0) / (others.sum() + DISEASES)
        square = (np.sum(squares[0] / own) + 0.25) / (found + 1.0)
    said = mean[0]
    strength, both = np.einsum("de,ef,df->d", said, unit, said), size * np.einsum("de,de->d", unit, said)
    alone = 1.0 - both**2 / (own * strength)
    return np.diag((1.0 - both / own) / alone) + ((1.0 - both / strength) / alone)[:, None] * said / size, chances[0]


def rows_of(name: str, seed: int, arm: str, scores: np.ndarray, truth: np.ndarray, genetic: np.ndarray, commit: str) -> list[dict[str, object]]:
    """Mean r2 and slope by the number of cases, from each disease's score'score, score'truth and truth'truth."""
    counts = case_counts()
    kinds = [(str(cases), counts == cases) for cases in CASES]
    rest = np.arange(DISEASES) >= RARE
    kinds += [("1000 to 5000", rest & (counts < 5000)), ("5000 to 30000", rest & (counts >= 5000))]
    return [{
        "scenario": name, "heritability": HERITABILITY, "seed": seed, "trained": "all", "people": 99_999, "records": COPIES * 10_000, "variants": "all",
        "method": arm, "scored": f"{cases} cases", "r2": float(np.mean((truth**2 / (scores * genetic))[members])),
        "slope": float(truth[members].sum() / scores[members].sum()), "diseases": int(members.sum()), "python": platform.python_version(), "commit": commit,
    } for cases, members in kinds]


def join(folder: Path, commit: str) -> list[dict[str, object]]:
    rows, share = [], case_counts() / 100_000
    for name, scenario in scenarios().items():
        parts = {int(path.stem.rsplit("_", 1)[1]): dict(np.load(path)) for path in sorted(folder.glob(f"{name}_[0-9]*.npz"))}
        if not parts:
            continue
        keys = ("covariance", "cross", "overlap")
        whole = [sum(values[key] for values in parts.values()) for key in keys]
        started = time.time()
        learned, chances = combined(*whole, np.mean([values["correlation"] for values in parts.values()], axis=0), share)
        kin = np.equal.outer(scenario.related, scenario.related) & ~np.eye(DISEASES, dtype=bool)
        print(f"{name}: {len(parts)} parts, weights in {time.time() - started:.0f} s; expected relatives {chances.sum():.1f}, true ones {kin.sum() if scenario.correlation else 0}, "
              f"of which found {chances[kin].sum() if scenario.correlation else 0:.1f}", flush=True)
        for seed, values in parts.items():
            weights = {"relatives": learned, "relatives_part": combined(*(values[key] for key in keys), values["correlation"], share)[0]}
            for arm in ("nothing", "told"):
                if f"{arm}_scores" in values:
                    rows += rows_of(name, seed, arm, np.diag(values[f"{arm}_scores"]), np.diag(values[f"{arm}_truth"]), values["genetic"], commit)
            for arm, added in weights.items():
                rows += rows_of(name, seed, arm, np.einsum("de,ef,df->d", added, values["nothing_scores"], added), np.einsum("de,ed->d", added, values["nothing_truth"]), values["genetic"], commit)
    return rows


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
        weights, _chances = combined(covariance, cross, 0.01 * np.diag(covariance), np.eye(DISEASES), share)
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
    parser.add_argument("step", choices=("part", "join", "cost"))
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
                started = time.time()
                np.savez(args.parts / f"{name}_{seed}.npz", **part(region, name, scenarios()[name], seed))
                print(f"{name} {seed}: {time.time() - started:.0f} s", flush=True)
        return
    rows = join(args.parts, args.commit)
    args.out.write_text(table_text((*FITS, "diseases"), rows))
    for key in dict.fromkeys((row["scenario"], row["method"]) for row in rows):
        own = [row for row in rows if (row["scenario"], row["method"]) == key]
        cells = {scored: [row for row in own if row["scored"] == scored] for scored in dict.fromkeys(row["scored"] for row in own)}
        print(*key, ", ".join(f"{scored.removesuffix(' cases')}: {np.mean([row['r2'] for row in some]):.4f} ({np.mean([row['slope'] for row in some]):.2f})" for scored, some in cells.items()), flush=True)


if __name__ == "__main__":
    main()
