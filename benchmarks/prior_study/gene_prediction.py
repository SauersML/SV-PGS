"""What the best scores hold of variants that break the same gene, calculated before the first trait was drawn (benchmarks/results/gene_sharing).

    python -m benchmarks.prior_study.gene_prediction --out benchmarks/results/gene_sharing/predicted.tsv

The setting is that of ``genes``: an effect per allele is b_j = sqrt(rho) c + sqrt(1 - rho) d_j, with one c for a gene's lost copies and one
for its added ones, and CAUSAL of the c and of the d_j not 0. Variants are unlinked, so a variant with k copies in training says
as much about its effect as one estimate with error variance 1 / k, for a phenotype of variance 1. Then the posterior means under the true
prior need no fit: with own effects only each variant stands alone, with genes only each gene's mean estimate does, and with both the
gene's shared effect is integrated on a grid, given which the variants are independent.

For unlinked normal effects of m equally frequent variants there is a closed form. With l = people x variance one variant explains,
L(x) = x / (1 + x) and k = rho + (1 - rho) / m, the scores hold the shares L(l), k L(k m l), and for both the second plus
(1 - 1 / m) (1 - rho) L((1 - rho) l). It is proved in the module SharedGeneEffect of github.com/SauersML/Descent.

Each row is a mean over ``--traits`` traits of 100 genes, ``low`` and ``high`` two standard errors of a mean over 16 traits.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks.prior_study.genes import CAUSAL, DOUBLING_SHARE, FREQUENCY, SV_SHARE
from benchmarks.summarize import PREDICTED, table_text

GROUPS = {"EUR": 2208, "AFR_admixed": 2919, "AMR_admixed": 1477, "EAS": 2178, "SAS": 2219}
"""How the cohort's people divide into ancestry groups, in 11,001 of them."""
SHARES = np.array(list(GROUPS.values())) / sum(GROUPS.values())
GENES, VARIANTS_PER_GENE = 100, 23.0
TRAINING = 10_000
"""The people for whom a strength is given."""
SCENARIOS = {"gene_0": 0.0, "gene_30": 0.3, "gene_70": 0.7, "gene_100": 1.0}
METHODS = "own effects only", "genes only", "both"
AT_ONCE = 50
PART = "r2 of the genes' part"
PLACES = {f"{PART}{suffix}": suffix for suffix in ("", " in carriers", " from variants without a carrier in training")}


def draw(rng: np.random.Generator, traits: int, people: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For each variant: its column (gene, and lost or added copy), its trait, the mean copies in a person of each group, and the
    copies among ``people``, the training people of each group."""
    genes = traits * GENES
    gene = np.repeat(np.arange(genes), rng.poisson(rng.exponential(VARIANTS_PER_GENE, genes)))
    group = rng.choice(SHARES.size, gene.size, p=SHARES)
    frequency = 1.0 / rng.uniform(1.0 / FREQUENCY[1], 1.0 / FREQUENCY[0], gene.size) / SHARES[group]
    copies = 2.0 * frequency[:, None] * (group[:, None] == np.arange(SHARES.size))
    return gene + genes * (rng.random(gene.size) < SV_SHARE * DOUBLING_SHARE), gene // GENES, copies, rng.poisson(copies @ people).astype(np.float64)


def effect_variance(strength: float) -> float:
    """The variance of an effect that is not 0: with rho = 1 people x variance of a gene is then ``strength`` on average."""
    mean_frequency = np.log(FREQUENCY[1] / FREQUENCY[0]) / (1.0 / FREQUENCY[0] - 1.0 / FREQUENCY[1])
    return strength / TRAINING / (VARIANTS_PER_GENE * 2.0 * mean_frequency)


def alone(precision: np.ndarray, estimate: np.ndarray, parts: list[tuple[float, float | np.ndarray]]) -> np.ndarray:
    """The posterior mean of each effect by itself; ``parts``: the probability and the variance of each part of its prior."""
    variance = np.array([np.broadcast_to(value, precision.shape) for _probability, value in parts])
    shrink = precision * variance / (1.0 + precision * variance)
    logs = np.log([probability for probability, _value in parts])[:, None] - 0.5 * np.log1p(precision * variance) + 0.5 * precision * estimate**2 * shrink
    weights = np.exp(logs - logs.max(axis=0))
    return (weights * shrink).sum(axis=0) * estimate / weights.sum(axis=0)


def together(column: np.ndarray, precision: np.ndarray, estimate: np.ndarray, columns: int, shared: float, own: float, causal: float = CAUSAL, points: int = 401) -> np.ndarray:
    """The posterior mean of each effect when both parts are there. ``shared``, ``own``: their variances where they are not 0. A variant
    nobody carried has the mean of its column's shared part."""
    seen = np.flatnonzero(precision > 0.0)
    at, k, y = column[seen], precision[seen], estimate[seen]
    grid = np.sqrt(shared) * 5.0 * np.sinh(np.linspace(-4.0, 4.0, points)) / np.sinh(4.0)
    density = causal * np.gradient(grid) * np.exp(-0.5 * grid**2 / shared) / np.sqrt(2.0 * np.pi * shared)
    values, chances = np.append(grid, 0.0), np.append(density, 1.0 - causal)
    shrink, half = k * own / (1.0 + k * own), 0.5 * np.log1p(k * own)
    logs, rest = np.empty((values.size, columns)), np.empty((values.size, seen.size))
    for index, (value, chance) in enumerate(zip(values, chances)):
        left = y - value
        fits = 0.5 * k * left**2
        present = causal * np.exp(np.minimum(fits * shrink - half, 700.0))
        logs[index] = np.bincount(at, np.log(1.0 - causal + present) - fits, columns) + np.log(chance + 1e-300)
        rest[index] = present / (1.0 - causal + present) * shrink * left
    weights = np.exp(logs - logs.max(axis=0))
    weights /= weights.sum(axis=0)
    effects = (values @ weights)[column]
    effects[seen] += np.einsum("ij,ij->j", weights[:, at], rest)
    return effects


def judged(trait: np.ndarray, copies: np.ndarray, score: np.ndarray, effect: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """r2 of each trait's score with its truth among all people and among those who carry a variant, whose number is Poisson."""
    def total(values: np.ndarray) -> np.ndarray:
        return np.bincount(trait, copies * values, AT_ONCE)

    def ratio(shared: np.ndarray, of_score: np.ndarray, of_truth: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(of_truth > 0.0, np.where(of_score > 1e-300, shared**2 / (of_score * of_truth), 0.0), np.nan)

    products = [total(one * other) for one, other in ((score, effect), (score, score), (effect, effect))]
    means, carriers = (total(score), total(effect)), -np.expm1(-total(np.ones(trait.size)))
    pairs = (0, 1), (0, 0), (1, 1)
    among = [(product_ + means[a] * means[b]) / carriers - means[a] * means[b] / carriers**2 for product_, (a, b) in zip(products, pairs)]
    return ratio(*products), ratio(*among)


def case(task: tuple[str, float, str, int, int]) -> list[dict[str, object]]:
    """The rows of one scenario, strength, training group and number of people."""
    scenario, strength, trained, people, traits = task
    rho, variance = SCENARIOS[scenario], effect_variance(strength)
    rng = np.random.default_rng([20261216, int(strength), people, int(10 * rho), trained == "all"])
    training = people * (SHARES if trained == "all" else np.array([name == trained for name in GROUPS], dtype=np.float64))
    found: dict[tuple[str, str, str], list[np.ndarray]] = {}
    for _ in range(0, traits, AT_ONCE):
        column, trait, copies, carried = draw(rng, AT_ONCE, training)
        columns = 2 * AT_ONCE * GENES
        shared, own = (np.sqrt(variance) * rng.standard_normal(size) * (rng.random(size) < CAUSAL) for size in (columns, column.size))
        effect = np.sqrt(rho) * shared[column] + np.sqrt(1.0 - rho) * own
        estimate = np.where(carried > 0.0, effect + rng.standard_normal(column.size) / np.sqrt(np.maximum(carried, 1.0)), 0.0)
        whole = np.bincount(column, carried, columns)
        slope = np.bincount(column, carried * estimate, columns) / np.maximum(whole, 1.0)
        spread = CAUSAL * (1.0 - rho) * variance * np.bincount(column, carried**2, columns) / np.maximum(whole, 1.0) ** 2
        one = CAUSAL * (1.0 - CAUSAL)
        scores = {
            "own effects only": alone(carried, estimate, [((1.0 - CAUSAL) ** 2, 0.0), (one, rho * variance), (one, (1.0 - rho) * variance), (CAUSAL**2, variance)]),
            "genes only": alone(whole, slope, [(1.0 - CAUSAL, spread), (CAUSAL, rho * variance + spread)])[column],
        }
        scores["both"] = together(column, carried, estimate, columns, rho * variance, (1.0 - rho) * variance) if rho else scores["own effects only"]
        for (method, score), (place, mean) in product(scores.items(), {"all": copies @ SHARES, **dict(zip(GROUPS, copies.T))}.items()):
            everybody, carriers = judged(trait, mean, score, effect)
            unseen, _carriers = judged(trait, mean * (carried == 0.0), score, effect)
            for measure, values in zip(PLACES, (everybody, carriers, unseen)):
                found.setdefault((place, measure, method), []).append(values)
    rows = []
    for (place, measure, method), parts in found.items():
        values = np.concatenate(parts)
        mean, error = float(np.nanmean(values)), float(np.nanstd(values, ddof=1)) / 4.0
        rows.append({"scenario": scenario, "heritability": f"{CAUSAL * GENES * strength / TRAINING:g}", "trained": trained, "people": people, "scored": place, "measure": measure,
                     "what": method, "predicted": round(mean, 4), "low": round(max(mean - 2.0 * error, 0.0), 4), "high": round(min(mean + 2.0 * error, 1.0), 4)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--traits", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    studies = ("all", TRAINING), ("EUR", TRAINING), ("all", 99_999)
    tasks = [(scenario, strength, trained, people, args.traits) for strength, (trained, people), scenario in product((1.0, 10.0), studies, SCENARIOS)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for part in pool.map(case, tasks) for row in part]
    args.out.write_text(table_text((*PREDICTED[:-1], "low", "high", "commit"), rows), encoding="utf-8")


if __name__ == "__main__":
    main()
