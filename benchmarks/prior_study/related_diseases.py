"""What does a rare disease gain from a common relative? The page is benchmarks/results/related_diseases.

A hundred made-up diseases on the same real mosaics. Relatives have effects at the same records, with a correlation; who is
related, and what else makes diseases occur together, is the scenario's. The steps:

    python -m benchmarks.prior_study.related_diseases part --cohort COHORT --parts OUT --seeds 0
    python -m benchmarks.prior_study.related_diseases again --cohort COHORT --parts OUT --seeds 0
    python -m benchmarks.prior_study.related_diseases join --parts OUT --out fits.tsv
    python -m benchmarks.prior_study.related_diseases cost

``part`` simulates and fits one sixtieth of a genome. ``again``, once all parts are there, fits it a second time with the relations that
they show. ``join`` learns from all parts who is related and adds up the finished
effects of the relatives (``combined``). It needs a few matrices of diseases x diseases from every part and no genotypes. ``cost``
times what that adds to separate fits, on random numbers of a real study's size.
"""

from __future__ import annotations

import argparse
import platform
import time
from collections.abc import Sequence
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


def turned(effects: np.ndarray, errors: np.ndarray, curvature: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """T, what turns the scores, and the precisions of the turned diseases. T' effects^-1 T = 1 and T' K errors^-1 K T is diagonal: with
    b = T z the entries of z are independent before and after the data are seen, if effects are Gaussian."""
    root, weight = np.linalg.cholesky(effects), np.linalg.solve(errors, np.diag(curvature))
    values, vectors = np.linalg.eigh(root.T @ (curvature[:, None] * weight) @ root)
    turn = root @ vectors
    return turn, weight @ turn, np.maximum(values, 0.0)


def posterior(gram: np.ndarray, score: np.ndarray, families: np.ndarray, errors: np.ndarray, effects: np.ndarray, curvature: np.ndarray,
              share: np.ndarray, variance: np.ndarray, seed: int, sweeps: int = SWEEPS, burn: int = BURN, at_once: bool = True) -> np.ndarray:
    """E b [copies, diseases, records] from ``score`` [copies, records, diseases], every family of diseases by itself.

    A family has effects at a record with probability ``share`` [records], then N(0, ``variance`` [records] x ``effects``
    [diseases, diseases]). The score is gram x b x ``curvature`` plus chance errors of covariance gram x ``errors``. The turned diseases of a
    family share nothing but whether they have an effect. Without ``at_once`` they do not share that either: each is a fit of its own."""
    labels = np.unique(families)
    members = [np.flatnonzero(families == label) for label in labels]
    begins = np.concatenate([[0], np.cumsum([len(own) for own in members])])
    scores, precision, turns = np.empty((score.shape[0], score.shape[2], score.shape[1]), dtype=np.float32), np.empty(score.shape[2]), []
    for own, begin in zip(members, begins):
        there = np.ix_(own, own)
        turn, reading, values = turned(effects[there], errors[there], curvature[own])
        scores[:, begin : begin + len(own)] = np.swapaxes(score[:, :, own] @ reading, 1, 2)
        precision[begin : begin + len(own)] = values
        turns.append(turn)
    first = begins if at_once else np.arange(score.shape[2] + 1)
    means = _sample(gram, scores, first, precision, np.repeat(share[None], len(first) - 1, axis=0), variance, sweeps, burn, seed)[0]
    result = np.empty(means.shape)
    for own, begin, turn in zip(members, begins, turns):
        result[:, own] = np.einsum("de,cej->cdj", turn, means[:, begin : begin + len(own)])
    return result


def odds_per_liability(share: np.ndarray) -> np.ndarray:
    """An effect on the liability becomes one on the log odds, to first order."""
    return norm.pdf(norm.ppf(share)) / (share * (1.0 - share))


@dataclass(frozen=True)
class Study:
    """The people's yes or no as the fits see it: ``score`` [copies, records, diseases] = gram x effects x ``curvature`` plus chance errors of
    covariance gram x ``errors``. ``orders`` says whose genotypes each copy holds; ``genetic`` [people, diseases] is the truth."""

    score: np.ndarray
    errors: np.ndarray
    correlation: np.ndarray
    genetic: np.ndarray
    orders: list[np.ndarray]


def observed(region: Region, effects: np.ndarray, share: np.ndarray, together: np.ndarray, common: float, rng: np.random.Generator) -> Study:
    """Who falls ill, from ``effects`` [copies, records, diseases] on the liability; the most liable ``share`` of the people do."""
    people, diseases = region.group.size, len(share)
    training, curvature = np.flatnonzero(~region.test), share * (1.0 - share)
    genetic, orders = np.zeros((people, diseases), dtype=np.float32), [region.shuffled(rng) for _copy in effects]
    for order, copy in zip(orders, effects):
        genetic[order] += region.genotypes @ copy.astype(np.float32)
    rest = np.sqrt(common) * rng.standard_normal((people, diseases))[:, together] + np.sqrt(1.0 - common) * rng.standard_normal((people, diseases))
    liability = genetic + np.sqrt(1.0 - HERITABILITY) * rest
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
        scores = np.zeros((region.group.size, truth.shape[1]), dtype=np.float32)
        for order, copy in zip(study.orders, means):
            scores[order[test]] += region.genotypes[test] @ copy.T.astype(np.float32)
        scores = region.within_groups(scores[test], test)
        result[f"{arm}_scores"], result[f"{arm}_truth"] = scores.T @ scores, scores.T @ truth
    return result | {"genetic": np.sum(truth**2, axis=0)}


def matrices(region: Region, study: Study, share: np.ndarray, fitted: dict[str, np.ndarray], first: str) -> dict[str, np.ndarray]:
    """What ``join`` needs, as matrices of diseases x diseases. The effects named ``first`` are the ones to learn relations from.
    ``covariance`` is that of their scores in training, b_d'G b_e; ``cross`` [e, d] is b_e'(score of d); ``overlap`` [e] is the
    variance of b_e'G b for the effects b of an unrelated disease."""
    gram, own = region.gram.astype(np.float64), fitted[first]
    products = [copy @ gram for copy in own]
    return scored(region, study, fitted) | {
        "correlation": study.correlation,
        "covariance": sum(product @ copy.T for product, copy in zip(products, own)),
        "overlap": HERITABILITY * sum(product**2 @ (ACTIVE * region.share * region.variance) for product in products),
        "cross": sum(copy @ values for copy, values in zip(own, study.score.astype(np.float64))) / odds_per_liability(share),
    }


def simulated(region: Region, name: str, scenario: Scenario, seed: int) -> Study:
    rng = np.random.default_rng([SEED, list(scenarios()).index(name), seed])
    rho, shape = scenario.correlation, (COPIES, region.place.size, DISEASES)
    causal = rng.random(shape) < ACTIVE * region.share[None, :, None]
    common, own = rng.standard_normal((2, *shape))
    effects = np.where(causal[:, :, scenario.related], np.sqrt(rho) * common[:, :, scenario.related] + np.sqrt(1.0 - rho) * own, 0.0)
    effects *= np.sqrt(HERITABILITY * region.variance)[None, :, None]
    return observed(region, effects, case_counts() / 100_000, scenario.together, scenario.common, rng)


def part(region: Region, name: str, scenario: Scenario, seed: int) -> dict[str, np.ndarray]:
    """The first round of one part of the genome."""
    study, share, rho = simulated(region, name, scenario, seed), case_counts() / 100_000, scenario.correlation
    curvature, slope = share * (1.0 - share), odds_per_liability(share)
    kin = np.where(np.equal.outer(scenario.related, scenario.related), rho, 0.0) + (1.0 - rho) * np.eye(DISEASES)
    arms = {"nothing": np.arange(DISEASES)} | ({"told": scenario.related} if rho > 0.0 else {})
    fitted = {arm: posterior(region.gram, study.score, families, study.errors, HERITABILITY * kin * np.outer(slope, slope), curvature, ACTIVE * region.share,
                             region.variance, seed) / slope[:, None] for arm, families in arms.items()}
    return matrices(region, study, share, fitted, "nothing")


@dataclass(frozen=True)
class Pairs:
    """What finished effects say about every pair of diseases, all [diseases, diseases] and on the liability scale. ``covariance`` b_d'G b_e
    is that of the finished scores. ``met`` [e, d] is b_e'G(true effects of d), measured with the precision ``information`` [d] / b_e'G b_e."""

    covariance: np.ndarray
    met: np.ndarray
    information: np.ndarray


def pairs(covariance: np.ndarray, cross: np.ndarray, overlap: np.ndarray, correlation: np.ndarray, share: np.ndarray) -> Pairs:
    """From the sums of ``matrices`` over the genome. The finished effects are posterior means, so that b_e'G(true effects of e) is b_e'G b_e
    on average. Then b_e's_e says how much chance error of e went into b_e, and the correlation of the diseases how much of
    that is in the score of d. Without it, b_e's_d is k_d b_e'G(true effects of d) plus noise: the chance error of d's score,
    and what the effects of an unrelated disease would give."""
    curvature, slope, own = share * (1.0 - share), odds_per_liability(share), np.diag(covariance)
    errors = correlation * np.sqrt(np.outer(curvature, curvature))
    chance = np.diag(cross) - curvature * own
    shared = errors / np.diag(errors)[:, None] * slope[:, None] / slope[None, :]
    return Pairs(covariance, (cross - shared * chance[:, None]) / curvature[None, :], 1.0 / (1.0 / (curvature * slope**2) + np.mean(overlap / own)))


def combined(seen: Pairs, sweeps: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """The weights [targets, diseases] that turn finished effects into better ones, and how likely each disease is a relative.

    The regression of d's true effects on all b_e gives m, what the others say about d. b_d and m overlap, because the relatives' effects lie
    where d's own do and because of shared chance errors. The two are added with the weights that solve their normal
    equations; both are posterior means, so the right side is b_d'G b_d and m'G m."""
    own, count = np.diag(seen.covariance), len(seen.covariance)
    size = np.sqrt(own)
    unit = seen.covariance / np.outer(size, size)
    field = ((seen.met / size[:, None]) * seen.information).T[None]
    # The other diseases stand for the variants: a few of them are relatives. How many, and how close, is learned from all targets;
    # the start counts as one relative with a weight of .5 for every target.
    often, square, others = 1.0 / count, 0.25, 1.0 - np.eye(count)
    for step in range(30):
        last = step == 29
        mean, squares, chances = _sample(unit.astype(np.float32), field.astype(np.float32), np.arange(count + 1), seen.information,
                                         often * others, square * own, sweeps if last else 200, 100, SEED + step)
        found = chances[0].sum()
        often = (found + 1.0) / (others.sum() + count)
        square = (np.sum(squares[0] / own) + 0.25) / (found + 1.0)
    said = mean[0]
    strength, both = np.einsum("de,ef,df->d", said, unit, said), size * np.einsum("de,de->d", unit, said)
    alone = 1.0 - both**2 / (own * strength)
    return np.diag((1.0 - both / own) / alone) + ((1.0 - both / strength) / alone)[:, None] * said / size, chances[0]


def relations(seen: Pairs, rounds: int = 300) -> np.ndarray:
    """The correlations of the diseases' true effects [diseases, diseases], positive definite, and 0 where nothing speaks for one.

    Each pair has a measured correlation with a known error. Behind them stand a few factors, on which every disease has loadings
    N(0, 1 / ``needed`` [factors]); a factor that the pairs do not need gets an endless precision and is gone (variational Bayes)."""
    own, count = np.diag(seen.covariance), len(seen.covariance)
    precision = seen.information[:, None] * own[None, :]
    measured = precision * (seen.met / own[:, None]).T
    # Both directions of a pair come from nearly the same data: the sum of the two is no more precise than the better one.
    measured = (measured + measured.T) / (precision + precision.T)
    precision = np.maximum(precision, precision.T)
    np.fill_diagonal(precision, 0.0)
    values, vectors = np.linalg.eigh(measured * precision / (precision + 4.0) * (1.0 - np.eye(count)))
    factors = min(count, 40)
    loading = vectors[:, -factors:] * np.sqrt(np.maximum(values[-factors:], 1e-3))
    spread, needed = np.repeat(np.eye(factors)[None] * 0.01, count, axis=0), np.full(factors, 4.0)
    for _round in range(rounds):
        for d in range(count):
            spread[d] = np.linalg.inv(np.diag(needed) + (loading.T * precision[d]) @ loading + np.einsum("e,ekl->kl", precision[d], spread))
            loading[d] = spread[d] @ (loading.T @ (precision[d] * measured[d]))
        needed = count / (np.sum(loading**2, axis=0) + np.einsum("dkk->k", spread))
    loading *= np.sqrt(np.minimum(1.0, 0.98 / np.maximum(np.sum(loading**2, axis=1), 1e-12)))[:, None]
    result = loading @ loading.T
    np.fill_diagonal(result, 1.0)
    return result


def rows_of(kinds: list[tuple[str, np.ndarray]], name: str, seed: int, arm: str, scores: np.ndarray, truth: np.ndarray, genetic: np.ndarray, commit: str) -> list[dict[str, object]]:
    """Mean r2 and slope for ``kinds`` of diseases, from each disease's score'score, score'truth and truth'truth."""
    return [{
        "scenario": name, "heritability": HERITABILITY, "seed": seed, "trained": "all", "people": 99_999, "records": COPIES * 10_000, "variants": "all",
        "method": arm, "scored": f"{cases} cases", "r2": float(np.mean((truth**2 / (scores * genetic))[members])),
        "slope": float(truth[members].sum() / scores[members].sum()), "diseases": int(members.sum()), "python": platform.python_version(), "commit": commit,
    } for cases, members in kinds]


def kinds_of_cases() -> list[tuple[str, np.ndarray]]:
    counts, rest = case_counts(), np.arange(DISEASES) >= RARE
    return [(str(cases), counts == cases) for cases in CASES] + [("1000 to 5000", rest & (counts < 5000)), ("5000 to 30000", rest & (counts >= 5000))]


def parts_of(folder: Path, name: str) -> dict[int, dict[str, np.ndarray]]:
    """Seed -> what ``part`` and, where it ran, ``again`` wrote."""
    found = {}
    for path in sorted(folder.glob(f"{name}_[0-9]*.npz")):
        if path.stem.rsplit("_", 1)[0] == name:
            second = folder / "again" / path.name
            found[int(path.stem.rsplit("_", 1)[1])] = dict(np.load(path)) | (dict(np.load(second)) if second.exists() else {})
    return found


def pairs_of(parts: Sequence[dict[str, np.ndarray]], share: np.ndarray) -> Pairs:
    sums = (sum(values[key] for values in parts) for key in ("covariance", "cross", "overlap"))
    return pairs(*sums, np.mean([values["correlation"] for values in parts], axis=0), share)


def again(region: Region, folder: Path, name: str, study: Study, share: np.ndarray, seed: int) -> None:
    """The second round of one part: the diseases are turned by what all parts say about their relations, each turned disease is
    fitted by itself, and the effects are turned back (``turned``)."""
    curvature, slope = share * (1.0 - share), odds_per_liability(share)
    known = relations(pairs_of(list(parts_of(folder, name).values()), share))
    effects = posterior(region.gram, study.score, np.zeros(len(share)), study.errors, HERITABILITY * known * np.outer(slope, slope), curvature,
                        ACTIVE * region.share, region.variance, seed, at_once=False) / slope[:, None]
    (folder / "again").mkdir(exist_ok=True)
    np.savez(folder / "again" / f"{name}_{seed}.npz", **scored(region, study, {"turned": effects}))


def joined(folder: Path, name: str, first: str, share: np.ndarray, related: np.ndarray, kinds: list[tuple[str, np.ndarray]], commit: str) -> list[dict[str, object]]:
    """The rows of one scenario: every arm in every part, and the effects of ``first`` added up with weights from all parts and from one."""
    parts = parts_of(folder, name)
    if not parts:
        return []
    started = time.time()
    seen = pairs_of(list(parts.values()), share)
    learned, chances = combined(seen)
    between, known = time.time(), relations(seen)
    apart = ~np.eye(len(share), dtype=bool)
    print(f"{name}: {len(parts)} parts, weights in {between - started:.0f} s; expected relatives {chances.sum():.1f}, true ones {related.sum()}, of which found {chances[related].sum():.1f}; "
          f"relations in {time.time() - between:.0f} s, mean correlation of relatives {known[related].mean() if related.any() else 0.0:.3f}, "
          f"root mean square of the others {np.sqrt(np.mean(known[apart & ~related] ** 2)) if (apart & ~related).any() else 0.0:.3f}", flush=True)
    rows = []
    for seed, values in parts.items():
        for arm in (key.removesuffix("_scores") for key in values if key.endswith("_scores")):
            rows += rows_of(kinds, name, seed, arm, np.diag(values[f"{arm}_scores"]), np.diag(values[f"{arm}_truth"]), values["genetic"], commit)
        for arm, added in {"relatives": learned, "relatives_part": combined(pairs_of([values], share))[0]}.items():
            scores, truth = np.einsum("de,ef,df->d", added, values[f"{first}_scores"], added), np.einsum("de,ed->d", added, values[f"{first}_truth"])
            rows += rows_of(kinds, name, seed, arm, scores, truth, values["genetic"], commit)
    return rows


def report(rows: list[dict[str, object]], out: Path) -> None:
    """Writes the rows and prints r2 and slope, and the change of r2 against the first arm with its standard error over the parts."""
    out.write_text(table_text((*FITS, "diseases"), rows))
    table = {}
    for row in rows:
        table.setdefault((row["scenario"], row["method"]), {}).setdefault(row["scored"].removesuffix(" cases"), {})[row["seed"]] = (row["r2"], row["slope"])
    for (name, arm), cells in table.items():
        base = next(own for (scenario, _arm), own in table.items() if scenario == name)
        line = []
        for scored, some in cells.items():
            gains = [r2 - base[scored][seed][0] for seed, (r2, _slope) in some.items()]
            line.append(f"{scored}: {np.mean([r2 for r2, _slope in some.values()]):.4f} ({np.mean([slope for _r2, slope in some.values()]):.2f}; {np.mean(gains):+.4f} +- {np.std(gains, ddof=1) / np.sqrt(len(gains)) if len(gains) > 1 else np.nan:.4f})")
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
        seen = pairs(covariance, cross, 0.01 * np.diag(covariance), np.eye(DISEASES), share)
        weights, _chances = combined(seen)
        seconds[call] = time.time() - started
    started = time.time()
    relations(seen)
    seconds["relations"] = time.time() - started
    started = time.time()
    for _block in range(blocks):
        effects = effects @ weights.T.astype(np.float32)
    seconds["adding the effects"] = time.time() - started
    print(f"{DISEASES} diseases, {records} records in {blocks} blocks of {block}, {numba.get_num_threads()} threads: "
          + ", ".join(f"{what} {taken:.1f} s" for what, taken in seconds.items())
          + f"; one block of LD {ld.nbytes / 1e6:.0f} MB, all effects {records * DISEASES * 4 / 1e6:.0f} MB, all scores of 100,000 people {100_000 * DISEASES * 4 / 1e6:.0f} MB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("part", "again", "join", "cost"))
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
    if args.step != "join":
        region = Region(args.cohort)
        args.parts.mkdir(parents=True, exist_ok=True)
        for seed in args.seeds:
            for name in args.scenarios:
                started, scenario = time.time(), scenarios()[name]
                if args.step == "part":
                    np.savez(args.parts / f"{name}_{seed}.npz", **part(region, name, scenario, seed))
                else:
                    again(region, args.parts, name, simulated(region, name, scenario, seed), case_counts() / 100_000, seed)
                print(f"{name} {seed}: {time.time() - started:.0f} s", flush=True)
        return
    apart = ~np.eye(DISEASES, dtype=bool)
    rows = []
    for name, scenario in scenarios().items():
        related = apart & np.equal.outer(scenario.related, scenario.related)
        rows += joined(args.parts, name, "nothing", case_counts() / 100_000, related, kinds_of_cases(), args.commit)
    report(rows, args.out)


if __name__ == "__main__":
    main()
